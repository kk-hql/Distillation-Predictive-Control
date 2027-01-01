"""Generate a self-contained local trajectory viewer using only Python stdlib."""

import json
from verify import root, rows, summary


def build():
    list(summary())
    data = {}
    for s in ["qp", "nmpc"]:
        data[s] = {}
        for a in rows(root / "data" / s / "metrics.csv"):
            c, m = a["scenario"], a["method"]
            t = rows(root / "data" / s / "traces" / m / (c + ".csv"))
            data[s].setdefault(c, {})[m] = {
                k: [round(float(r[k]), 8) for r in t]
                for k in ["reference", "true_y", "R", "delta_R"]
            }
            data[s][c][m]["metrics"] = [float(a[k]) for k in ["iae", "tv", "rmse"]]
    return (
        (root / "docs/viewer.html")
        .read_text(encoding="utf8")
        .replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    (root / "explorer.html").write_text(build(), encoding="utf8")
