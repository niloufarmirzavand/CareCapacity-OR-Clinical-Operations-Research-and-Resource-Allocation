"""
Plan evaluation: dose-volume histograms, dose metrics and clinical-goal checks.

Metric naming follows the usual conventions:

    D95    dose (Gy) received by at least 95 % of the structure volume
    D2     near-maximum dose (2 % of the volume gets at least this much)
    Dmax   maximum voxel dose
    Dmean  mean dose
    V20    percentage of the volume receiving at least 20 Gy
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .phantom import Phantom
from .protocols import ClinicalGoal, SiteProtocol


_METRIC_RE = re.compile(r"^(D|V)(\d+(?:\.\d+)?|max|mean|min)$", re.IGNORECASE)


# --------------------------------------------------------------------------
# Low-level metrics
# --------------------------------------------------------------------------
def dose_at_volume(doses: np.ndarray, volume_pct: float) -> float:
    """D_v: minimum dose received by the hottest `volume_pct` % of voxels."""
    if doses.size == 0:
        return float("nan")
    return float(np.percentile(doses, 100.0 - volume_pct))


def volume_at_dose(doses: np.ndarray, dose_gy: float) -> float:
    """V_d: percent of voxels receiving at least `dose_gy`."""
    if doses.size == 0:
        return float("nan")
    return float(100.0 * np.mean(doses >= dose_gy))


def metric(doses: np.ndarray, name: str) -> float:
    """Evaluate a metric string such as 'D95', 'Dmax', 'Dmean' or 'V20'."""
    m = _METRIC_RE.match(name.strip())
    if not m:
        raise ValueError(f"Can't parse metric '{name}'")
    kind, arg = m.group(1).upper(), m.group(2).lower()
    if kind == "D":
        if arg == "max":
            return float(doses.max()) if doses.size else float("nan")
        if arg == "min":
            return float(doses.min()) if doses.size else float("nan")
        if arg == "mean":
            return float(doses.mean()) if doses.size else float("nan")
        return dose_at_volume(doses, float(arg))
    if arg in ("max", "min", "mean"):
        raise ValueError(f"'{name}' is not a valid volume metric")
    return volume_at_dose(doses, float(arg))


def cumulative_dvh(doses: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Percent volume receiving >= each dose bin."""
    if doses.size == 0:
        return np.zeros_like(bins)
    sorted_d = np.sort(doses)
    above = doses.size - np.searchsorted(sorted_d, bins, side="left")
    return 100.0 * above / doses.size


def dvh_table(phantom: Phantom, dose_grid: np.ndarray, n_bins: int = 200) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    top = max(dose_grid.max() * 1.05, phantom.prescription_gy * 1.15)
    bins = np.linspace(0, top, n_bins)
    out = {}
    for name, s in phantom.structures.items():
        if s.kind == "body":
            continue
        out[name] = (bins, cumulative_dvh(dose_grid[s.mask], bins))
    return out


# --------------------------------------------------------------------------
# Plan-level indices
# --------------------------------------------------------------------------
def conformity_indices(phantom: Phantom, dose_grid: np.ndarray, isodose_pct: float = 95.0) -> Dict[str, float]:
    """RTOG conformity index, Paddick CI and the homogeneity index."""
    tv = phantom.primary_target().mask
    level = phantom.prescription_gy * isodose_pct / 100.0
    piv = (dose_grid >= level) & phantom.body
    tv_piv = tv & piv

    n_tv, n_piv, n_overlap = tv.sum(), piv.sum(), tv_piv.sum()
    rtog = n_piv / n_tv if n_tv else float("nan")
    paddick = (n_overlap ** 2) / (n_tv * n_piv) if n_tv and n_piv else 0.0

    d_t = dose_grid[tv]
    d2, d98, d50 = (dose_at_volume(d_t, v) for v in (2, 98, 50))
    hi = (d2 - d98) / d50 if d50 > 0 else float("nan")
    return {"RTOG_CI": float(rtog), "Paddick_CI": float(paddick), "HI": float(hi)}


def gradient_index(phantom: Phantom, dose_grid: np.ndarray) -> float:
    """Volume of the 50 % isodose over volume of the 100 % isodose (lower = sharper fall-off)."""
    rx = phantom.prescription_gy
    v100 = ((dose_grid >= rx) & phantom.body).sum()
    v50 = ((dose_grid >= 0.5 * rx) & phantom.body).sum()
    return float(v50 / v100) if v100 else float("inf")


def integral_dose(phantom: Phantom, dose_grid: np.ndarray) -> float:
    """Sum of dose over body voxels, in Gy * litre (2-D slab approximation)."""
    voxel_l = (phantom.voxel_mm ** 2) * 4.0 / 1e6
    return float(dose_grid[phantom.body].sum() * voxel_l)


# --------------------------------------------------------------------------
# Clinical goals
# --------------------------------------------------------------------------
@dataclass
class GoalCheck:
    goal: ClinicalGoal
    achieved: float
    passed: bool
    margin: float          # positive = slack, negative = violation (same unit as goal)

    def status(self) -> str:
        if self.passed:
            return "PASS"
        return "FAIL" if self.goal.priority == 1 else "MISS"


def evaluate_goals(phantom: Phantom, dose_grid: np.ndarray, protocol: SiteProtocol) -> List[GoalCheck]:
    checks = []
    for g in protocol.goals:
        if g.structure not in phantom.structures:
            continue
        d = dose_grid[phantom.structures[g.structure].mask]
        val = metric(d, g.metric)
        if g.comparator == "<=":
            margin = g.value - val
        elif g.comparator == ">=":
            margin = val - g.value
        else:
            raise ValueError(f"Bad comparator {g.comparator}")
        checks.append(GoalCheck(g, val, margin >= -1e-9, margin))
    return checks


def plan_summary(phantom: Phantom, dose_grid: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Standard metrics for every structure - handy for tables and CSV export."""
    rows = {}
    for name, s in phantom.structures.items():
        if s.kind == "body":
            continue
        d = dose_grid[s.mask]
        rows[name] = {
            "Dmean": float(d.mean()),
            "Dmax": float(d.max()),
            "D2": dose_at_volume(d, 2),
            "D50": dose_at_volume(d, 50),
            "D95": dose_at_volume(d, 95),
            "D98": dose_at_volume(d, 98),
        }
    return rows


def format_goal_table(checks: List[GoalCheck]) -> str:
    lines = [f"{'Clinical goal':<34}{'Achieved':>10}{'Margin':>9}  Status",
             "-" * 62]
    for c in checks:
        unit = "%" if c.goal.metric.startswith("V") else "Gy"
        lines.append(f"{c.goal.label():<34}{c.achieved:>8.2f}{unit:>2}{c.margin:>+9.2f}  {c.status()}")
    return "\n".join(lines)
