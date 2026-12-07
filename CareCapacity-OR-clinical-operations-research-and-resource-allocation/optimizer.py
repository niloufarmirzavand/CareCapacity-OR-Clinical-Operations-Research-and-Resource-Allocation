"""
Fluence-map optimization.

We solve

        minimize    sum_k w_k * f_k(A x)  +  lambda * smooth(x)
        subject to  x >= 0

where every f_k is a convex (or, for DVH terms, piecewise-convex) quadratic
penalty on the dose in one structure. The solver is an accelerated projected
gradient method (FISTA) with a backtracking line search, so there is no need
for an external QP solver.

A small outer loop then nudges objective weights when a must-meet clinical goal
is still failing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dose import Beam, DoseInfluenceMatrix
from .phantom import Phantom, dilate
from .protocols import ObjectiveSpec, SiteProtocol


# --------------------------------------------------------------------------
# Objective terms
# --------------------------------------------------------------------------
class Term:
    """Base class: a weighted penalty on the dose in a subset of voxels."""

    def __init__(self, name: str, rows: np.ndarray, dose: float, weight: float):
        self.name = name
        self.rows = rows
        self.dose = float(dose)
        self.weight = float(weight)

    def value_grad(self, d: np.ndarray) -> Tuple[float, np.ndarray]:
        """Return (value, gradient w.r.t. the dose in self.rows)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name}, {self.dose:.1f} Gy, w={self.weight:g})"


class MinDose(Term):
    """Quadratic penalty on under-dosage: mean( (D - d)_+^2 )."""

    def value_grad(self, d):
        gap = np.maximum(self.dose - d, 0.0)
        n = len(d)
        return self.weight * float(gap @ gap) / n, -2.0 * self.weight * gap / n


class MaxDose(Term):
    """Quadratic penalty on over-dosage: mean( (d - D)_+^2 )."""

    def value_grad(self, d):
        gap = np.maximum(d - self.dose, 0.0)
        n = len(d)
        return self.weight * float(gap @ gap) / n, 2.0 * self.weight * gap / n


class MeanDose(Term):
    """Penalise the structure mean only when it exceeds the target value."""

    def value_grad(self, d):
        n = len(d)
        excess = d.mean() - self.dose
        if excess <= 0:
            return 0.0, np.zeros_like(d)
        return self.weight * excess ** 2, np.full_like(d, 2.0 * self.weight * excess / n)


class DVHMax(Term):
    """Dose-volume objective: at most `volume_pct` % may receive more than `dose`.

    Classic formulation: sort voxel doses, find the dose at the allowed volume
    and penalise only the voxels between the limit and that dose. Voxels that
    are allowed to be hot are left alone, so the optimizer is free to spend the
    "allowance" where it helps the target most.
    """

    def __init__(self, name, rows, dose, weight, volume_pct):
        super().__init__(name, rows, dose, weight)
        self.volume_pct = float(volume_pct)

    def value_grad(self, d):
        n = len(d)
        allowed = int(np.floor(self.volume_pct / 100.0 * n))
        order = np.argsort(-d)
        d_at_v = d[order[allowed]] if allowed < n else -np.inf
        grad = np.zeros_like(d)
        if d_at_v <= self.dose:
            return 0.0, grad
        sel = order[allowed:]
        sel = sel[d[sel] > self.dose]
        gap = d[sel] - self.dose
        grad[sel] = 2.0 * self.weight * gap / n
        return self.weight * float(gap @ gap) / n, grad


_KIND_TO_TERM = {
    "min_dose": MinDose,
    "max_dose": MaxDose,
    "mean_dose": MeanDose,
}


# --------------------------------------------------------------------------
# Problem / result containers
# --------------------------------------------------------------------------
@dataclass
class OptimizationSettings:
    max_iter: int = 400
    tol: float = 1e-6
    smoothness: float = 0.02        # penalty on neighbouring-beamlet differences
    reweight_rounds: int = 2
    reweight_factor: float = 1.8
    verbose: bool = False


@dataclass
class PlanResult:
    phantom: Phantom
    beams: List[Beam]
    fluence: np.ndarray
    dose_grid: np.ndarray
    history: List[float]
    terms: List[Term]
    runtime_s: float
    technique: str = "IMRT"
    notes: List[str] = field(default_factory=list)

    @property
    def modulation_index(self) -> float:
        """How "busy" the fluence maps are (0 = flat open fields).

        Average, over beams, of the total variation of the beamlet profile
        divided by its mean. Highly modulated plans take longer to deliver and
        are more sensitive to motion, so we use this in technique scoring.
        """
        vals = []
        for b in self.beams:
            xb = self.fluence[b.columns]
            if len(xb) < 2 or xb.mean() <= 0:
                vals.append(0.0)
                continue
            vals.append(np.abs(np.diff(xb)).sum() / xb.mean() / len(xb))
        return float(np.mean(vals)) if vals else 0.0


class FluenceProblem:
    """Ties a dose-influence matrix to a list of objective terms."""

    def __init__(self, dij: DoseInfluenceMatrix, terms: Sequence[Term],
                 smoothness: float = 0.0, matrix: Optional[np.ndarray] = None,
                 beam_columns: Optional[List[np.ndarray]] = None):
        self.dij = dij
        self.A = dij.A if matrix is None else matrix
        self.terms = list(terms)
        self.smoothness = smoothness
        self.beam_columns = beam_columns if beam_columns is not None else [b.columns for b in dij.beams]

    def objective(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        d = self.A @ x
        total = 0.0
        grad_d = np.zeros_like(d)
        for t in self.terms:
            v, g = t.value_grad(d[t.rows])
            total += v
            grad_d[t.rows] += g
        grad = self.A.T @ grad_d

        if self.smoothness > 0:
            for cols in self.beam_columns:
                if cols is None or len(cols) < 2:
                    continue
                xb = x[cols]
                diff = np.diff(xb)
                total += self.smoothness * float(diff @ diff)
                g = np.zeros_like(xb)
                g[:-1] -= 2 * self.smoothness * diff
                g[1:] += 2 * self.smoothness * diff
                grad[cols] += g
        return total, grad


def fista(problem: FluenceProblem, x0: np.ndarray, max_iter: int = 400,
          tol: float = 1e-6, callback: Optional[Callable[[int, float], None]] = None):
    """Accelerated projected gradient with backtracking on the Lipschitz constant."""
    x = np.maximum(x0, 0.0)
    y = x.copy()
    t = 1.0
    L = 1.0
    f_prev, _ = problem.objective(x)
    history = [f_prev]

    for it in range(max_iter):
        fy, gy = problem.objective(y)
        while True:
            x_new = np.maximum(y - gy / L, 0.0)
            fx, _ = problem.objective(x_new)
            step = x_new - y
            if fx <= fy + gy @ step + 0.5 * L * (step @ step) + 1e-12:
                break
            L *= 2.0
            if L > 1e12:
                break
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = x_new + ((t - 1) / t_new) * (x_new - x)

        # adaptive restart keeps FISTA monotone-ish on non-smooth DVH terms
        if fx > history[-1]:
            y = x_new.copy()
            t_new = 1.0

        x, t = x_new, t_new
        history.append(fx)
        L *= 0.9  # let the step grow again
        if callback:
            callback(it, fx)
        if abs(history[-2] - fx) <= tol * max(1.0, abs(fx)):
            break
    return x, history


# --------------------------------------------------------------------------
# High-level planning
# --------------------------------------------------------------------------
def build_terms(dij: DoseInfluenceMatrix, protocol: SiteProtocol) -> List[Term]:
    ph = dij.phantom
    terms: List[Term] = []
    for spec in protocol.objectives:
        if spec.structure not in ph.structures:
            continue
        rows = dij.structure_rows(ph.structures[spec.structure].mask)
        if len(rows) == 0:
            continue
        terms.append(_term_from_spec(spec, rows))

    # Normal-tissue fall-off ring keeps dose from spilling into the body.
    target = np.zeros(ph.shape, dtype=bool)
    for t in ph.targets():
        target |= t.mask
    falloff = ph.body & ~dilate(target, 2)
    rows = dij.structure_rows(falloff)
    terms.append(MaxDose("NormalTissue", rows, protocol.falloff_fraction * ph.prescription_gy,
                         protocol.falloff_weight))
    return terms


def _term_from_spec(spec: ObjectiveSpec, rows: np.ndarray) -> Term:
    if spec.kind == "dvh_max":
        return DVHMax(spec.structure, rows, spec.dose, spec.weight, spec.volume_pct or 50.0)
    cls = _KIND_TO_TERM.get(spec.kind)
    if cls is None:
        raise ValueError(f"Unknown objective kind '{spec.kind}'")
    return cls(spec.structure, rows, spec.dose, spec.weight)


def _initial_fluence(A: np.ndarray, target_rows: np.ndarray, rx: float) -> np.ndarray:
    """Uniform fluence scaled so the mean target dose equals the prescription."""
    x0 = np.ones(A.shape[1])
    mean_t = (A[target_rows] @ x0).mean()
    return x0 * rx / max(mean_t, 1e-9)


def optimize_plan(dij: DoseInfluenceMatrix, protocol: SiteProtocol,
                  settings: OptimizationSettings = OptimizationSettings(),
                  technique: str = "IMRT", open_fields: bool = False) -> PlanResult:
    """Run inverse planning for a set of beams.

    If ``open_fields`` is True we optimize one weight per beam (forward-planned
    3D conformal style) instead of individual beamlet intensities.
    """
    from .evaluation import evaluate_goals  # local import to avoid a cycle

    tic = time.perf_counter()
    ph = dij.phantom
    terms = build_terms(dij, protocol)
    target_rows = dij.structure_rows(ph.primary_target().mask)

    if open_fields:
        matrix = dij.beam_aggregated()
        problem = FluenceProblem(dij, terms, 0.0, matrix=matrix,
                                 beam_columns=[None] * len(dij.beams))
    else:
        matrix = dij.A
        problem = FluenceProblem(dij, terms, settings.smoothness)

    x = _initial_fluence(matrix, target_rows, ph.prescription_gy)
    full_history: List[float] = []
    notes: List[str] = []

    for rnd in range(settings.reweight_rounds + 1):
        x, hist = fista(problem, x, settings.max_iter, settings.tol)
        full_history.extend(hist)
        dose_grid = dij.to_grid(matrix @ x)
        checks = evaluate_goals(ph, dose_grid, protocol)
        failing = [c for c in checks if not c.passed and c.goal.priority == 1]
        if not failing or rnd == settings.reweight_rounds:
            break
        for c in failing:
            for term in problem.terms:
                if term.name == c.goal.structure:
                    term.weight *= settings.reweight_factor
        notes.append(f"round {rnd + 1}: boosted weights for "
                     + ", ".join(sorted({c.goal.structure for c in failing})))

    if open_fields:
        # expand per-beam weights to per-beamlet fluence for reporting
        fluence = np.zeros(dij.n_beamlets)
        for w, b in zip(x, dij.beams):
            fluence[b.columns] = w
    else:
        fluence = x

    dose_grid = dij.to_grid(matrix @ x)
    return PlanResult(ph, dij.beams, fluence, dose_grid, full_history, problem.terms,
                      time.perf_counter() - tic, technique, notes)
