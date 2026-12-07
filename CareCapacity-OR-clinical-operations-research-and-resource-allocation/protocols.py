"""
Clinical goals and optimization recipes per disease site.

Two different things live here and it's worth keeping them apart:

* ClinicalGoal   - what the physician wants to *see* in the final plan
                   ("rectum V50 < 35 %"). Used for evaluation and scoring.
* ObjectiveSpec  - what we ask the *optimizer* to minimize. These are softer,
                   usually a bit tighter than the goals, and carry weights.

NOTE: the numbers below are illustrative values in the spirit of commonly used
dose-volume guidance. They are scaled for this 2-D toy model and are not a
clinical protocol. Do not use them for patient care. Users should replace the sample data with their own institutional data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ClinicalGoal:
    structure: str
    metric: str             # "D95", "Dmax", "Dmean", "V50" (percent volume above 50 Gy) ...
    comparator: str         # "<=" or ">="
    value: float            # Gy for dose metrics, % for volume metrics
    priority: int = 2       # 1 = must meet, 2 = important, 3 = nice to have

    def label(self) -> str:
        unit = "%" if self.metric.startswith("V") else "Gy"
        return f"{self.structure} {self.metric} {self.comparator} {self.value:g} {unit}"


@dataclass(frozen=True)
class ObjectiveSpec:
    structure: str
    kind: str               # "min_dose", "max_dose", "mean_dose", "dvh_max", "uniform"
    dose: float             # Gy
    weight: float
    volume_pct: Optional[float] = None   # only for dvh_max


@dataclass(frozen=True)
class SiteProtocol:
    site: str
    goals: List[ClinicalGoal]
    objectives: List[ObjectiveSpec]
    # Normal-tissue fall-off ring: penalise dose above this fraction of Rx
    falloff_fraction: float = 0.65
    falloff_weight: float = 4.0


def _prostate(rx: float) -> SiteProtocol:
    goals = [
        ClinicalGoal("PTV", "D95", ">=", 0.95 * rx, 1),
        ClinicalGoal("PTV", "D2", "<=", 1.07 * rx, 1),
        ClinicalGoal("Rectum", "V48", "<=", 50.0, 1),
        ClinicalGoal("Rectum", "Dmean", "<=", 35.0, 2),
        ClinicalGoal("Bladder", "V48", "<=", 50.0, 2),
        ClinicalGoal("Bladder", "Dmean", "<=", 35.0, 3),
        ClinicalGoal("FemHead_L", "Dmax", "<=", 40.0, 2),
        ClinicalGoal("FemHead_R", "Dmax", "<=", 40.0, 2),
    ]
    obj = [
        ObjectiveSpec("PTV", "min_dose", rx, 120.0),
        ObjectiveSpec("PTV", "max_dose", 1.04 * rx, 60.0),
        ObjectiveSpec("Rectum", "dvh_max", 45.0, 12.0, volume_pct=40.0),
        ObjectiveSpec("Rectum", "mean_dose", 28.0, 6.0),
        ObjectiveSpec("Bladder", "dvh_max", 45.0, 6.0, volume_pct=40.0),
        ObjectiveSpec("Bladder", "mean_dose", 28.0, 3.0),
        ObjectiveSpec("FemHead_L", "max_dose", 35.0, 4.0),
        ObjectiveSpec("FemHead_R", "max_dose", 35.0, 4.0),
    ]
    return SiteProtocol("prostate", goals, obj)


def _head_neck(rx: float) -> SiteProtocol:
    goals = [
        ClinicalGoal("PTV", "D95", ">=", 0.95 * rx, 1),
        ClinicalGoal("PTV", "D2", "<=", 1.08 * rx, 1),
        ClinicalGoal("SpinalCord", "Dmax", "<=", 45.0, 1),
        ClinicalGoal("Parotid_L", "Dmean", "<=", 26.0, 2),
        ClinicalGoal("Parotid_R", "Dmean", "<=", 26.0, 2),
        ClinicalGoal("Mandible", "Dmax", "<=", 72.0, 3),
    ]
    obj = [
        ObjectiveSpec("PTV", "min_dose", rx, 120.0),
        ObjectiveSpec("PTV", "max_dose", 1.04 * rx, 60.0),
        ObjectiveSpec("SpinalCord", "max_dose", 38.0, 40.0),
        ObjectiveSpec("Parotid_L", "mean_dose", 20.0, 8.0),
        ObjectiveSpec("Parotid_R", "mean_dose", 20.0, 8.0),
        ObjectiveSpec("Mandible", "max_dose", 68.0, 4.0),
    ]
    return SiteProtocol("head_neck", goals, obj)


def _lung(rx: float) -> SiteProtocol:
    goals = [
        ClinicalGoal("PTV", "D95", ">=", 0.95 * rx, 1),
        ClinicalGoal("PTV", "D2", "<=", 1.10 * rx, 2),
        ClinicalGoal("SpinalCord", "Dmax", "<=", 45.0, 1),
        ClinicalGoal("Lungs", "V20", "<=", 30.0, 1),
        ClinicalGoal("Lungs", "Dmean", "<=", 18.0, 2),
        ClinicalGoal("Heart", "Dmean", "<=", 20.0, 2),
        ClinicalGoal("Esophagus", "Dmean", "<=", 34.0, 3),
    ]
    obj = [
        ObjectiveSpec("PTV", "min_dose", rx, 120.0),
        ObjectiveSpec("PTV", "max_dose", 1.05 * rx, 50.0),
        ObjectiveSpec("SpinalCord", "max_dose", 38.0, 30.0),
        ObjectiveSpec("Lungs", "dvh_max", 18.0, 10.0, volume_pct=25.0),
        ObjectiveSpec("Lungs", "mean_dose", 12.0, 6.0),
        ObjectiveSpec("Heart", "mean_dose", 14.0, 5.0),
        ObjectiveSpec("Esophagus", "mean_dose", 25.0, 3.0),
    ]
    return SiteProtocol("lung", goals, obj)


_REGISTRY = {"prostate": _prostate, "head_neck": _head_neck, "lung": _lung}


def protocol_for(site: str, prescription_gy: float) -> SiteProtocol:
    try:
        return _REGISTRY[site](prescription_gy)
    except KeyError:
        raise KeyError(f"No protocol defined for site '{site}'") from None


def goals_by_structure(protocol: SiteProtocol) -> Dict[str, List[ClinicalGoal]]:
    out: Dict[str, List[ClinicalGoal]] = {}
    for g in protocol.goals:
        out.setdefault(g.structure, []).append(g)
    return out
