import sys, unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from verify import summary, rows


class ArchiveTests(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(
            [[str(v) for v in r] for r in summary()],
            [list(r.values()) for r in rows(root / "data/summary.csv")],
        )

    def test_replay(self):
        for suite in ["qp", "nmpc"]:
            d = root / "data" / suite
            expected = {
                (a["method"], a["scenario"]): a for a in rows(d / "metrics.csv")
            }
            replay = rows(d / "replay.csv")
            self.assertEqual({a["method"] for a in replay}, {k[0] for k in expected})
            for a in replay:
                orig = expected[a["method"], a["scenario"]]
                for k in ["iae", "tv", "rmse"]:
                    self.assertAlmostEqual(float(a[k]), float(orig[k]), delta=1e-6)
