from pathlib import Path
import sys, unittest
from unittest.mock import Mock, patch
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
import ffdl
from nmpc import NMPC
from plant import unorm, uphysical


class ControlTests(unittest.TestCase):
    def test_units(self):
        np.testing.assert_allclose(
            uphysical(unorm(np.array([1.0, 3.0, 10.0]))), [1.0, 3.0, 10.0]
        )

    def test_lift(self):
        f, G = ffdl.lift_prediction(
            np.array([[0.5, 2.0], [0.5, 2.0], [0.5, 2.0]]),
            1.0,
            np.array([0.2]),
            np.array([]),
            2,
        )
        np.testing.assert_allclose(f + G @ np.array([0.1, -0.1]), [1.3, 1.25, 1.225])

    def test_ablation(self):
        a, b = ffdl.FFDL(), ffdl.FFDL(use_history=False)
        for c in [a, b]:
            c.update(0.04, 0.02)
        np.testing.assert_allclose(a.phi, b.phi)
        self.assertFalse(np.allclose(a.predict(0.1)[0], b.predict(0.1)[0]))
        np.testing.assert_allclose(b.predict(0.1)[0], 0.1)
        np.testing.assert_allclose(a.phi, b.phi)

    def test_limits(self):
        for R, target in [(9.99, 2.0), (1.01, -2.0), (3.0, 1.0)]:
            v, meta = ffdl.solve_moves(np.zeros(4), np.eye(4), target, 0.01, unorm(R))
            self.assertLessEqual(meta["plan_violation"], 1e-7)
            self.assertTrue(np.all(abs(3 * v) <= 0.1000001))
            self.assertTrue(
                np.all(
                    (R + 3 * v.cumsum() >= 0.999999) & (R + 3 * v.cumsum() <= 10.000001)
                )
            )

    def test_fallback_injection(self):
        fake = Mock()
        fake.stats.return_value = {"success": False}
        with patch.dict(ffdl._SOLVERS, {2: fake}):
            v, meta = ffdl.solve_moves(np.zeros(2), np.eye(2), 1.0, 0.1, 0.0)
        self.assertTrue(meta["qp_fallback"])
        np.testing.assert_allclose(v, [0.1 / 3, 0.1 / 3], atol=1e-7)

    def test_no_privileged_inputs(self):
        c = NMPC.__new__(NMPC)
        c.mode = "nominal_output"
        for kw in [{"privileged_state": np.zeros(34)}, {"privileged_alpha": 1.65}]:
            with self.assertRaises(ValueError):
                c.act(0.9, 0.91, **kw)

    def test_bias(self):
        c = NMPC.__new__(NMPC)
        c.mode = "nominal_output"
        c.shadow = np.zeros(33)
        c.shadow[0] = 0.9
        c.u = c.bias = 0.0
        c.lam = 10.0
        c.bias_gain = 1.0
        c.solver = Mock()
        c.solver.act.return_value = (0.0, {})
        c.act(0.92, 0.91)
        args = c.solver.act.call_args.args
        self.assertAlmostEqual(args[3], 0.02)
        self.assertEqual(args[4], 1.6)
