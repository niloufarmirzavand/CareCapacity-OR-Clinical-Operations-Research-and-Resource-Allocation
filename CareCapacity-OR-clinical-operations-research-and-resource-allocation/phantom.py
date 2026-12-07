"""
Synthetic 2-D patient phantoms.

Real treatment planning works on a CT volume with contoured structures. For a
self-contained research prototype we don't need real
patient images, so this module builds simple axial "slices" out of ellipses and
circles that roughly mimic the anatomy of three common disease sites:

    * prostate   - target sits between bladder (anterior) and rectum (posterior)
    * head_neck  - a wide target wrapping around the airway, cord and parotids nearby
    * lung       - a small target inside low-density lung, heart and cord nearby

The geometry is intentionally crude, but it is enough to exercise the dose
engine, the optimizer and the plan-evaluation code in a realistic way:
targets abut organs-at-risk (OARs), tissues have different densities, and the
trade-off between coverage and sparing is real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


GRID_SIZE = 64          # voxels per side
VOXEL_MM = 4.0          # in-plane voxel size, so the slice is ~25.6 cm wide


@dataclass
class Structure:
    """One contoured region of interest."""

    name: str
    kind: str                 # "body", "target" or "oar"
    mask: np.ndarray          # boolean array, same shape as the phantom grid
    color: str = "#999999"
    density: float = 1.0      # relative electron density (water = 1.0)

    @property
    def n_voxels(self) -> int:
        return int(self.mask.sum())

    def volume_cc(self, voxel_mm: float, slice_mm: float = 4.0) -> float:
        """Volume assuming each voxel is voxel_mm x voxel_mm x slice_mm."""
        return self.n_voxels * voxel_mm * voxel_mm * slice_mm / 1000.0


@dataclass
class Phantom:
    """A synthetic axial slice with its structures and prescription."""

    site: str
    shape: Tuple[int, int]
    voxel_mm: float
    isocenter: Tuple[float, float]           # (row, col) in voxel coordinates
    prescription_gy: float
    fractions: int
    structures: Dict[str, Structure] = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    @property
    def body(self) -> np.ndarray:
        return self.structures["BODY"].mask

    @property
    def dose_per_fraction(self) -> float:
        return self.prescription_gy / self.fractions

    def targets(self) -> List[Structure]:
        return [s for s in self.structures.values() if s.kind == "target"]

    def oars(self) -> List[Structure]:
        return [s for s in self.structures.values() if s.kind == "oar"]

    def primary_target(self) -> Structure:
        targets = self.targets()
        if not targets:
            raise ValueError(f"Phantom '{self.site}' has no target structure")
        return targets[0]

    def density_map(self) -> np.ndarray:
        """Relative density per voxel; air outside the body is zero.

        Structures are painted in insertion order, so a later structure wins
        where two of them overlap (e.g. a tumour drawn inside the lung).
        """
        rho = np.zeros(self.shape, dtype=float)
        rho[self.body] = 1.0
        for s in self.structures.values():
            if s.kind == "body":
                continue
            if s.density != 1.0 or s.kind == "target":
                rho[s.mask] = s.density
        return rho

    def describe(self) -> str:
        lines = [f"Phantom: {self.site}  ({self.shape[0]}x{self.shape[1]} @ {self.voxel_mm} mm)",
                 f"Prescription: {self.prescription_gy:.1f} Gy in {self.fractions} fx "
                 f"({self.dose_per_fraction:.2f} Gy/fx)"]
        for s in self.structures.values():
            lines.append(f"  - {s.name:<14} {s.kind:<7} {s.n_voxels:5d} voxels  "
                         f"{s.volume_cc(self.voxel_mm):7.1f} cc  rho={s.density:.2f}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Primitive shapes
# --------------------------------------------------------------------------
def _grid(shape: Tuple[int, int]):
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    return rows.astype(float), cols.astype(float)


def ellipse(shape, center, radii, angle_deg: float = 0.0) -> np.ndarray:
    """Filled ellipse. center=(row, col), radii=(r_row, r_col)."""
    rows, cols = _grid(shape)
    dr, dc = rows - center[0], cols - center[1]
    if angle_deg:
        a = np.deg2rad(angle_deg)
        dr, dc = dr * np.cos(a) + dc * np.sin(a), -dr * np.sin(a) + dc * np.cos(a)
    return (dr / radii[0]) ** 2 + (dc / radii[1]) ** 2 <= 1.0


def circle(shape, center, radius) -> np.ndarray:
    return ellipse(shape, center, (radius, radius))


def dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """4-connected binary dilation without pulling in scipy.ndimage."""
    out = mask.copy()
    for _ in range(iterations):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def ring(mask: np.ndarray, inner: int, outer: int) -> np.ndarray:
    """Shell between `inner` and `outer` voxels around a mask."""
    return dilate(mask, outer) & ~dilate(mask, inner)


# --------------------------------------------------------------------------
# Site builders
# --------------------------------------------------------------------------
def _prostate() -> Phantom:
    shape = (GRID_SIZE, GRID_SIZE)
    body = ellipse(shape, (32, 32), (22, 30))
    ptv = circle(shape, (32, 32), 6.5)
    bladder = ellipse(shape, (22.5, 32), (5.5, 7.5)) & body
    rectum = circle(shape, (41, 32), 3.8) & body
    fem_l = circle(shape, (33, 11), 4.2) & body
    fem_r = circle(shape, (33, 53), 4.2) & body

    ph = Phantom("prostate", shape, VOXEL_MM, (32.0, 32.0), 60.0, 20)
    ph.structures = {
        "BODY": Structure("BODY", "body", body, "#d9d9d9"),
        "PTV": Structure("PTV", "target", ptv, "#d62728"),
        "Bladder": Structure("Bladder", "oar", bladder, "#e6c229"),
        "Rectum": Structure("Rectum", "oar", rectum, "#8c564b"),
        "FemHead_L": Structure("FemHead_L", "oar", fem_l, "#17becf", density=1.4),
        "FemHead_R": Structure("FemHead_R", "oar", fem_r, "#1f77b4", density=1.4),
    }
    return ph


def _head_neck() -> Phantom:
    shape = (GRID_SIZE, GRID_SIZE)
    body = circle(shape, (32, 32), 25)
    airway = circle(shape, (25, 32), 2.5)
    ptv = ellipse(shape, (29, 32), (9, 13)) & ~dilate(airway, 1)
    cord = circle(shape, (44, 32), 2.6)
    ptv &= ~dilate(cord, 4)
    par_l = circle(shape, (27, 15), 4.5)
    par_r = circle(shape, (27, 49), 4.5)
    mandible = ring(circle(shape, (20, 32), 11), 0, 2) & (_grid(shape)[0] < 20)

    ph = Phantom("head_neck", shape, VOXEL_MM, (30.0, 32.0), 70.0, 35)
    ph.structures = {
        "BODY": Structure("BODY", "body", body, "#d9d9d9"),
        "PTV": Structure("PTV", "target", ptv, "#d62728"),
        "SpinalCord": Structure("SpinalCord", "oar", cord, "#2ca02c"),
        "Parotid_L": Structure("Parotid_L", "oar", par_l, "#9467bd"),
        "Parotid_R": Structure("Parotid_R", "oar", par_r, "#e377c2"),
        "Mandible": Structure("Mandible", "oar", mandible & body, "#7f7f7f", density=1.6),
        "Airway": Structure("Airway", "oar", airway, "#ffffff", density=0.05),
    }
    return ph


def _lung() -> Phantom:
    shape = (GRID_SIZE, GRID_SIZE)
    body = ellipse(shape, (32, 32), (23, 30))
    lung_r = ellipse(shape, (30, 19), (14, 9))      # patient right = image left
    lung_l = ellipse(shape, (30, 45), (14, 9))
    heart = ellipse(shape, (35, 38), (7, 8)) & ~lung_l
    cord = circle(shape, (49, 32), 2.4)
    esoph = circle(shape, (42, 32), 2.0)
    ptv = circle(shape, (25, 21), 5.0)

    lungs = (lung_r | lung_l) & ~ptv
    ph = Phantom("lung", shape, VOXEL_MM, (25.0, 21.0), 60.0, 30)
    ph.structures = {
        "BODY": Structure("BODY", "body", body, "#d9d9d9"),
        "Lungs": Structure("Lungs", "oar", lungs, "#aec7e8", density=0.25),
        "PTV": Structure("PTV", "target", ptv, "#d62728", density=1.0),
        "Heart": Structure("Heart", "oar", heart, "#ff9896"),
        "SpinalCord": Structure("SpinalCord", "oar", cord, "#2ca02c"),
        "Esophagus": Structure("Esophagus", "oar", esoph, "#ffbb78"),
    }
    return ph


_BUILDERS = {
    "prostate": _prostate,
    "head_neck": _head_neck,
    "lung": _lung,
}


def available_sites() -> List[str]:
    return sorted(_BUILDERS)


def build_phantom(site: str) -> Phantom:
    """Return a fresh phantom for one of the supported disease sites."""
    key = site.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _BUILDERS:
        raise KeyError(f"Unknown site '{site}'. Choose from: {', '.join(available_sites())}")
    return _BUILDERS[key]()
