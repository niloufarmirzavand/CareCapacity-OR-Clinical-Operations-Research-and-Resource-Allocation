"""
A small pencil-beam dose engine.

Each treatment beam is split into narrow "beamlets" (think of one MLC leaf
pair). For every beamlet we pre-compute how much dose it deposits in every
voxel of the body for one unit of fluence. Stacking those columns gives the
dose-influence matrix A, so that

        dose = A @ x          (x = beamlet intensities, x >= 0)

which is the standard linear model used in fluence-map optimization.


* a build-up region near the skin and exponential attenuation with depth,
* radiological depth (low-density lung lets the beam travel further),
* inverse-square fall-off from the source,
* Gaussian lateral penumbra that widens with depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy.special import erf

from .phantom import Phantom


@dataclass(frozen=True)
class BeamPhysics:
    """Parameters of the 6 MV-like analytic beam model."""

    mu_per_mm: float = 0.0047         # effective linear attenuation in water
    buildup_mm: float = 12.0          # depth scale of the build-up region
    sad_mm: float = 1000.0            # source-axis distance
    sigma0_mm: float = 3.5            # penumbra width at the surface
    sigma_slope: float = 0.025        # extra penumbra per mm of depth
    ray_step_mm: float = 2.0          # step used when tracing radiological depth


@dataclass
class Beam:
    """One static beam (gantry angle) split into beamlets."""

    angle_deg: float
    beamlet_mm: float = 5.0
    max_field_mm: float = 200.0
    label: Optional[str] = None
    # filled in by the dose engine:
    offsets_mm: Optional[np.ndarray] = None
    columns: Optional[np.ndarray] = None   # indices of this beam's columns in A

    @property
    def name(self) -> str:
        return self.label or f"G{int(round(self.angle_deg)) % 360:03d}"

    @property
    def n_beamlets(self) -> int:
        return 0 if self.offsets_mm is None else len(self.offsets_mm)


def equispaced_beams(n: int, start_deg: float = 0.0, beamlet_mm: float = 5.0) -> List[Beam]:
    """n beams spread evenly over 360 degrees."""
    step = 360.0 / n
    return [Beam((start_deg + i * step) % 360.0, beamlet_mm) for i in range(n)]


def arc_beams(start_deg: float, stop_deg: float, control_points: int,
              beamlet_mm: float = 5.0) -> List[Beam]:
    """Approximate a rotational arc with a set of static control points."""
    span = (stop_deg - start_deg) % 360.0 or 360.0
    angles = start_deg + np.arange(control_points) * span / control_points
    return [Beam(a % 360.0, beamlet_mm, label=f"CP{i:02d}") for i, a in enumerate(angles)]


class DoseInfluenceMatrix:
    """Dose-influence matrix restricted to voxels inside the body."""

    def __init__(self, phantom: Phantom, beams: Sequence[Beam],
                 physics: BeamPhysics = BeamPhysics(), margin_mm: float = 8.0):
        self.phantom = phantom
        self.beams = list(beams)
        self.physics = physics
        self.margin_mm = margin_mm

        self.voxel_index = np.flatnonzero(phantom.body.ravel())
        self._rows, self._cols = np.unravel_index(self.voxel_index, phantom.shape)
        self.A = self._build()

    # ------------------------------------------------------------------ public
    @property
    def n_voxels(self) -> int:
        return self.A.shape[0]

    @property
    def n_beamlets(self) -> int:
        return self.A.shape[1]

    def dose(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x

    def to_grid(self, dose_body: np.ndarray) -> np.ndarray:
        """Scatter a body-voxel dose vector back onto the full 2-D grid."""
        grid = np.zeros(self.phantom.shape, dtype=float)
        grid.ravel()[self.voxel_index] = dose_body
        return grid

    def structure_rows(self, mask: np.ndarray) -> np.ndarray:
        """Row indices of A that belong to a structure mask."""
        return np.flatnonzero(mask.ravel()[self.voxel_index])

    def beam_aggregated(self) -> np.ndarray:
        """Collapse each beam's beamlets into a single open-field column.

        Used for forward-planned 3D-conformal plans where only beam weights
        are optimized and the aperture is the target projection.
        """
        cols = [self.A[:, b.columns].sum(axis=1) for b in self.beams]
        return np.column_stack(cols)

    # ------------------------------------------------------------------ build
    def _voxel_positions_mm(self):
        ph = self.phantom
        y = (self._rows - ph.isocenter[0]) * ph.voxel_mm   # +y = posterior
        x = (self._cols - ph.isocenter[1]) * ph.voxel_mm   # +x = patient left
        return x, y

    def _radiological_depth(self, x, y, ux, uy) -> np.ndarray:
        """Trace from each voxel back towards the source summing density."""
        ph = self.phantom
        rho = ph.density_map()
        step = self.physics.ray_step_mm
        n_steps = int(np.ceil(np.hypot(*ph.shape) * ph.voxel_mm / step)) + 1
        depth = np.zeros_like(x)
        for k in range(1, n_steps):
            px = x - k * step * ux
            py = y - k * step * uy
            c = np.rint(px / ph.voxel_mm + ph.isocenter[1]).astype(int)
            r = np.rint(py / ph.voxel_mm + ph.isocenter[0]).astype(int)
            inside = (r >= 0) & (r < ph.shape[0]) & (c >= 0) & (c < ph.shape[1])
            if not inside.any():
                break
            contrib = np.zeros_like(x)
            contrib[inside] = rho[r[inside], c[inside]]
            depth += contrib * step
        # half a step for the voxel itself
        depth += 0.5 * step * rho[self._rows, self._cols]
        return depth

    def _target_projection(self, vx, vy, x, y):
        """Lateral extent (in mm) of all targets in this beam's eye view."""
        ph = self.phantom
        tmask = np.zeros(ph.shape, dtype=bool)
        for t in ph.targets():
            tmask |= t.mask
        in_target = tmask[self._rows, self._cols]
        s = x[in_target] * vx + y[in_target] * vy
        return s.min() - self.margin_mm, s.max() + self.margin_mm

    def _build(self) -> np.ndarray:
        phys = self.physics
        x, y = self._voxel_positions_mm()
        columns = []
        col_cursor = 0

        for beam in self.beams:
            theta = np.deg2rad(beam.angle_deg)
            # Gantry 0 = beam enters from anterior (top of image) heading posterior.
            ux, uy = -np.sin(theta), np.cos(theta)     # direction of travel
            vx, vy = np.cos(theta), np.sin(theta)      # lateral (beam's-eye) axis

            s_vox = x * vx + y * vy                    # lateral position of voxel
            t_vox = x * ux + y * uy                    # distance past isocentre
            depth = self._radiological_depth(x, y, ux, uy)

            pdd = (1.0 - np.exp(-depth / phys.buildup_mm)) * np.exp(-phys.mu_per_mm * depth)
            inv_sq = (phys.sad_mm / (phys.sad_mm + t_vox)) ** 2
            sigma = phys.sigma0_mm + phys.sigma_slope * depth
            central = pdd * inv_sq

            lo, hi = self._target_projection(vx, vy, x, y)
            lo = max(lo, -beam.max_field_mm / 2)
            hi = min(hi, beam.max_field_mm / 2)
            n = max(1, int(np.ceil((hi - lo) / beam.beamlet_mm)))
            centre = 0.5 * (lo + hi)
            offsets = centre + (np.arange(n) - (n - 1) / 2.0) * beam.beamlet_mm

            # Gaussian penumbra integrated exactly over the beamlet width.
            half = beam.beamlet_mm / 2.0
            root2s = np.sqrt(2.0) * sigma
            block = np.empty((len(x), n), dtype=float)
            for j, off in enumerate(offsets):
                d = s_vox - off
                lateral = 0.5 * (erf((d + half) / root2s) - erf((d - half) / root2s))
                block[:, j] = central * lateral

            beam.offsets_mm = offsets
            beam.columns = np.arange(col_cursor, col_cursor + n)
            col_cursor += n
            columns.append(block)

        A = np.hstack(columns)
        A[A < 1e-4] = 0.0
        # Scale so a unit fluence across all beamlets gives ~1 Gy-ish values in
        # the target; makes optimizer step sizes and weights well behaved.
        t_rows = np.zeros(len(x), dtype=bool)
        for t in self.phantom.targets():
            t_rows |= t.mask[self._rows, self._cols]
        ref = A[t_rows].sum(axis=1).mean() if t_rows.any() else A.sum(axis=1).max()
        A /= max(ref, 1e-9)
        return A
