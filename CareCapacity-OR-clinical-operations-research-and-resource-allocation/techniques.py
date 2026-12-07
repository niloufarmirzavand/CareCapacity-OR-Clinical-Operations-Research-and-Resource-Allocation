"""
Treatment-technique selection.

For a given patient (phantom + protocol) we build a plan with every candidate
delivery technique and score them on the things a radiation oncology team
actually weighs:

    1. Clinical-goal compliance, weighted by goal priority
    2. Target coverage and homogeneity
    3. Dose to normal tissue (integral dose, gradient index)
    4. Delivery cost: machine-minutes per fraction and plan complexity

The result is a ranked table plus a recommendation, and the recommended
technique's machine time feeds straight into the scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .dose import Beam, DoseInfluenceMatrix, arc_beams, equispaced_beams
from .evaluation import (GoalCheck, conformity_indices, evaluate_goals, gradient_index,
                         integral_dose)
from .optimizer import OptimizationSettings, PlanResult, optimize_plan
from .phantom import Phantom
from .protocols import SiteProtocol


@dataclass(frozen=True)
class Technique:
    key: str
    label: str
    n_beams: int
    modulated: bool
    arc: bool
    slot_minutes: int            # chair time per fraction incl. setup + imaging
    planning_hours: float        # dosimetry effort
    capability: str              # what the machine must support
    smoothness: float = 0.02

    def beams(self) -> List[Beam]:
        if self.arc:
            return arc_beams(181.0, 179.0, self.n_beams)
        if self.n_beams == 4:
            return [Beam(a) for a in (0.0, 90.0, 180.0, 270.0)]
        return equispaced_beams(self.n_beams)


CATALOG: Dict[str, Technique] = {
    "3DCRT": Technique("3DCRT", "3D conformal (4-field box)", 4, False, False, 12, 2.0, "3D"),
    "IMRT5": Technique("IMRT5", "Step-and-shoot IMRT, 5 fields", 5, True, False, 18, 5.0, "IMRT"),
    "IMRT7": Technique("IMRT7", "Step-and-shoot IMRT, 7 fields", 7, True, False, 20, 6.0, "IMRT"),
    "VMAT": Technique("VMAT", "VMAT single arc (24 control points)", 24, True, True, 14, 6.0, "VMAT",
                      smoothness=0.08),
}


@dataclass
class ScoreWeights:
    """How much each part of the score matters. Sums don't need to be 1."""

    goal_compliance: float = 60.0
    coverage: float = 15.0
    homogeneity: float = 8.0
    conformity: float = 10.0
    normal_tissue: float = 7.0
    delivery_time: float = 6.0
    complexity: float = 4.0


@dataclass
class TechniqueResult:
    technique: Technique
    plan: PlanResult
    checks: List[GoalCheck]
    indices: Dict[str, float]
    score: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)
    eligible: bool = True

    @property
    def n_must_fail(self) -> int:
        return sum(1 for c in self.checks if not c.passed and c.goal.priority == 1)

    @property
    def n_pass(self) -> int:
        return sum(1 for c in self.checks if c.passed)


def _goal_compliance(checks: List[GoalCheck]) -> float:
    """0..1, priority-weighted, with partial credit for near misses."""
    prio_w = {1: 3.0, 2: 2.0, 3: 1.0}
    total = sum(prio_w.get(c.goal.priority, 1.0) for c in checks) or 1.0
    got = 0.0
    for c in checks:
        w = prio_w.get(c.goal.priority, 1.0)
        if c.passed:
            got += w
        else:
            # relative miss, softened: a 2 % miss still earns a little credit
            rel = abs(c.margin) / max(abs(c.goal.value), 1e-6)
            got += w * max(0.0, 1.0 - rel / 0.05)
    return got / total


def evaluate_technique(phantom: Phantom, protocol: SiteProtocol, tech: Technique,
                       settings: Optional[OptimizationSettings] = None) -> TechniqueResult:
    settings = settings or OptimizationSettings()
    s = OptimizationSettings(max_iter=settings.max_iter, tol=settings.tol,
                             smoothness=tech.smoothness,
                             reweight_rounds=settings.reweight_rounds,
                             reweight_factor=settings.reweight_factor)
    dij = DoseInfluenceMatrix(phantom, tech.beams())
    plan = optimize_plan(dij, protocol, s, technique=tech.key, open_fields=not tech.modulated)
    checks = evaluate_goals(phantom, plan.dose_grid, protocol)
    idx = conformity_indices(phantom, plan.dose_grid)
    idx["GI"] = gradient_index(phantom, plan.dose_grid)
    idx["IntegralDose"] = integral_dose(phantom, plan.dose_grid)
    t = phantom.primary_target().mask
    rx = phantom.prescription_gy
    idx["Coverage_V95"] = float(100.0 * np.mean(plan.dose_grid[t] >= 0.95 * rx))
    idx["Modulation"] = plan.modulation_index
    return TechniqueResult(tech, plan, checks, idx)


def score_results(results: List[TechniqueResult], weights: ScoreWeights = ScoreWeights()) -> List[TechniqueResult]:
    """Fill in a 0-100 score per technique and sort best-first.

    Plan-relative terms (integral dose, delivery time) are scaled against the
    best candidate, so the score answers "which of *these* options is
    best for *this* patient", not an absolute quality number.
    """
    if not results:
        return results

    def ratio_to_best(vals):
        """best value / this value, so the best candidate gets 1.0 and a plan
        that is twice as costly gets 0.5 - gentler than min-max scaling."""
        v = np.maximum(np.asarray(vals, dtype=float), 1e-9)
        return v.min() / v

    integral = ratio_to_best([r.indices["IntegralDose"] for r in results])
    time_ = ratio_to_best([r.technique.slot_minutes for r in results])
    complexity = np.array([1.0 / (1.0 + 2.0 * r.indices["Modulation"]) for r in results])

    w = weights
    total_w = (w.goal_compliance + w.coverage + w.homogeneity + w.conformity
               + w.normal_tissue + w.delivery_time + w.complexity)

    for i, r in enumerate(results):
        comp = {
            "goals": _goal_compliance(r.checks),
            "coverage": min(1.0, r.indices["Coverage_V95"] / 98.0),
            "homogeneity": float(np.clip(1.0 - r.indices["HI"] / 0.25, 0, 1)),
            "conformity": float(np.clip(r.indices["Paddick_CI"], 0, 1)),
            "normal_tissue": float(integral[i]),
            "delivery_time": float(time_[i]),
            "complexity": float(complexity[i]),
        }
        r.components = comp
        r.score = 100.0 * (w.goal_compliance * comp["goals"] + w.coverage * comp["coverage"]
                           + w.homogeneity * comp["homogeneity"] + w.conformity * comp["conformity"]
                           + w.normal_tissue * comp["normal_tissue"]
                           + w.delivery_time * comp["delivery_time"]
                           + w.complexity * comp["complexity"]) / total_w
        # Never recommend a plan that breaks a must-meet constraint if another doesn't.
        r.eligible = r.n_must_fail == 0

    any_eligible = any(r.eligible for r in results)
    results.sort(key=lambda r: ((r.eligible or not any_eligible), r.score), reverse=True)
    return results


def compare_techniques(phantom: Phantom, protocol: SiteProtocol,
                       keys: Optional[List[str]] = None,
                       weights: ScoreWeights = ScoreWeights(),
                       settings: Optional[OptimizationSettings] = None) -> List[TechniqueResult]:
    keys = keys or list(CATALOG)
    results = [evaluate_technique(phantom, protocol, CATALOG[k], settings) for k in keys]
    return score_results(results, weights)


def ranking_table(results: List[TechniqueResult]) -> str:
    head = (f"{'#':<3}{'Technique':<36}{'Score':>7}{'Goals':>8}{'V95%':>7}"
            f"{'HI':>7}{'CI':>7}{'min/fx':>8}  Note")
    lines = [head, "-" * len(head)]
    for i, r in enumerate(results, 1):
        note = "recommended" if i == 1 else ("" if r.eligible else "violates must-meet goal")
        lines.append(f"{i:<3}{r.technique.label:<36}{r.score:>7.1f}"
                     f"{r.n_pass:>4}/{len(r.checks):<3}{r.indices['Coverage_V95']:>7.1f}"
                     f"{r.indices['HI']:>7.3f}{r.indices['Paddick_CI']:>7.2f}"
                     f"{r.technique.slot_minutes:>8d}  {note}")
    return "\n".join(lines)
