import unittest

import numpy as np

from oracle_rt.dose import Beam, DoseInfluenceMatrix, equispaced_beams
from oracle_rt.evaluation import (cumulative_dvh, dose_at_volume, evaluate_goals, metric,
                                  volume_at_dose)
from oracle_rt.optimizer import DVHMax, MaxDose, MeanDose, MinDose, optimize_plan
from oracle_rt.phantom import build_phantom, dilate
from oracle_rt.protocols import protocol_for
from oracle_rt.techniques import CATALOG, compare_techniques


class TestPhantoms(unittest.TestCase):
    def test_all_sites_have_body_target_and_oars(self):
        for site in ("prostate", "head_neck", "lung"):
            ph = build_phantom(site)
            self.assertIn("BODY", ph.structures)
            self.assertTrue(ph.targets())
            self.assertTrue(ph.oars())
            # every structure lives inside the body contour
            for s in ph.structures.values():
                self.assertFalse((s.mask & ~ph.body).any(), s.name)

    def test_lung_density_is_low(self):
        ph = build_phantom("lung")
        rho = ph.density_map()
        self.assertLess(rho[ph.structures["Lungs"].mask].mean(), 0.5)
        self.assertAlmostEqual(rho[ph.structures["PTV"].mask].mean(), 1.0)

    def test_dilate_grows_mask(self):
        m = np.zeros((9, 9), bool)
        m[4, 4] = True
        self.assertEqual(dilate(m, 1).sum(), 5)

    def test_unknown_site(self):
        with self.assertRaises(KeyError):
            build_phantom("pancreas")


class TestDoseEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ph = build_phantom("prostate")
        cls.dij = DoseInfluenceMatrix(cls.ph, equispaced_beams(5))

    def test_matrix_is_nonnegative_and_sized(self):
        self.assertEqual(self.dij.A.shape[0], int(self.ph.body.sum()))
        self.assertTrue((self.dij.A >= 0).all())
        self.assertEqual(self.dij.A.shape[1], sum(b.n_beamlets for b in self.dij.beams))

    def test_single_beam_attenuates_with_depth(self):
        dij = DoseInfluenceMatrix(self.ph, [Beam(0.0)])
        dose = dij.to_grid(dij.A @ np.ones(dij.n_beamlets))
        col = int(self.ph.isocenter[1])
        rows = np.flatnonzero(self.ph.body[:, col])
        profile = dose[rows, col]
        # past the build-up region the beam should keep falling off
        peak = int(np.argmax(profile))
        self.assertLess(profile[-1], profile[peak])

    def test_targets_get_dose_from_uniform_fluence(self):
        dose = self.dij.to_grid(self.dij.A @ np.ones(self.dij.n_beamlets))
        ptv = self.ph.structures["PTV"].mask
        self.assertGreater(dose[ptv].mean(), dose[self.ph.body & ~dilate(ptv, 6)].mean())


class TestMetrics(unittest.TestCase):
    def test_dvh_and_metrics(self):
        d = np.linspace(0, 100, 101)
        self.assertAlmostEqual(volume_at_dose(d, 50), 100 * 51 / 101, places=6)
        self.assertAlmostEqual(dose_at_volume(d, 50), 50.0, places=6)
        self.assertAlmostEqual(metric(d, "Dmax"), 100.0)
        self.assertAlmostEqual(metric(d, "Dmean"), 50.0)
        dvh = cumulative_dvh(d, np.array([0, 50, 101]))
        self.assertEqual(dvh[0], 100.0)
        self.assertEqual(dvh[-1], 0.0)

    def test_bad_metric(self):
        with self.assertRaises(ValueError):
            metric(np.ones(3), "Q12")
        with self.assertRaises(ValueError):
            metric(np.ones(3), "Vmax")


class TestObjectiveGradients(unittest.TestCase):
    """Finite-difference check of every objective term."""

    def _check(self, term, d):
        _, g = term.value_grad(d)
        eps = 1e-6
        for i in range(0, len(d), max(1, len(d) // 7)):
            dp, dm = d.copy(), d.copy()
            dp[i] += eps
            dm[i] -= eps
            num = (term.value_grad(dp)[0] - term.value_grad(dm)[0]) / (2 * eps)
            self.assertAlmostEqual(num, g[i], places=4)

    def test_terms(self):
        rng = np.random.default_rng(1)
        d = rng.uniform(20, 80, 40)
        rows = np.arange(40)
        for t in (MinDose("t", rows, 60, 3), MaxDose("t", rows, 50, 2), MeanDose("t", rows, 30, 1.5),
                  DVHMax("t", rows, 45, 2, volume_pct=30)):
            self._check(t, d)


class TestOptimizer(unittest.TestCase):
    def test_plan_meets_target_goals(self):
        ph = build_phantom("prostate")
        protocol = protocol_for(ph.site, ph.prescription_gy)
        dij = DoseInfluenceMatrix(ph, CATALOG["IMRT7"].beams())
        plan = optimize_plan(dij, protocol)
        self.assertTrue((plan.fluence >= 0).all())
        self.assertLess(plan.history[-1], plan.history[0])
        checks = {c.goal.label(): c for c in evaluate_goals(ph, plan.dose_grid, protocol)}
        d95 = [c for k, c in checks.items() if k.startswith("PTV D95")][0]
        self.assertTrue(d95.passed)

    def test_imrt_beats_3d_on_parotids(self):
        ph = build_phantom("head_neck")
        protocol = protocol_for(ph.site, ph.prescription_gy)
        res = {r.technique.key: r for r in compare_techniques(ph, protocol, ["3DCRT", "IMRT7"])}
        par = ph.structures["Parotid_L"].mask
        self.assertLess(res["IMRT7"].plan.dose_grid[par].mean(),
                        res["3DCRT"].plan.dose_grid[par].mean())
        self.assertGreater(res["IMRT7"].score, res["3DCRT"].score)


if __name__ == "__main__":
    unittest.main()
