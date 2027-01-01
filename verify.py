"""Validate test traces and print per-controller macro averages. Standard library only."""

import csv, json, hashlib
import math
from pathlib import Path
from statistics import mean
from collections import defaultdict

root = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(ok, location):
    if not ok:
        raise ValueError(str(location))


def summary():
    for suite, methods, cases in [("qp", 7, 6), ("nmpc", 6, 8)]:
        folder = root / "data" / suite
        protocol = json.loads((root / "configs" / suite / "protocol.json").read_text())
        scenarios = {c["name"]: c for c in protocol["test"]}
        refs = [
            v for v in protocol["reference"] for _ in range(protocol["segment_steps"])
        ]
        noise = {}
        grouped = defaultdict(dict)
        for a in rows(folder / "metrics.csv"):
            method, case = a["method"], a["scenario"]
            file = folder / "traces" / method / (case + ".csv")
            trace = rows(file)
            check(
                a["failed"] == "False"
                and len(trace) == int(a["steps"]) == 300
                and case not in grouped[method],
                file,
            )
            check(case in scenarios and a["split"] == "test", file)
            sc = scenarios[case]
            deviations = []
            plans = []
            last = 3
            errors, moves = [], []
            for i, b in enumerate(trace, 1):
                step, ref, y, u, du = map(
                    float,
                    (b[k] for k in ("step", "reference", "true_y", "R", "delta_R")),
                )
                check(
                    i == step
                    and 1 - 1e-8 <= u <= 10 + 1e-8
                    and abs(du) <= 0.1 + 1e-8
                    and abs(u - last - du) < 1e-8,
                    (file, i),
                )
                check(ref == refs[i - 1], (file, i, "target"))
                deviations.append(float(b["measured_y"]) - y)
                if suite == "qp":
                    expected = (
                        sc.get("alpha_after", sc["alpha"])
                        if i > sc.get("switch", 150)
                        else sc["alpha"]
                    )
                    check(
                        abs(float(b["true_alpha"]) - expected) < 1e-10,
                        (file, i, "alpha"),
                    )
                if method != "PID":
                    plans.append(float(b["plan_violation"]))
                last = u
                errors.append(abs(y - ref))
                moves.append(abs(du))
            baseline = noise.setdefault(case, deviations)
            check(
                all(abs(x - y) < 1e-12 for x, y in zip(baseline, deviations)),
                (file, "noise"),
            )
            if not sc.get("noise"):
                check(all(abs(x) < 1e-12 for x in deviations), file)
            check(
                all(math.isfinite(x) for x in plans)
                and abs(max(plans, default=0) - float(a["max_plan_violation"])) < 1e-8,
                file,
            )
            if method.endswith("_QP") or method.startswith(
                ("FFDL_no", "FFDL_alt", "NMPC", "FFDL_tracking", "FFDL_smooth")
            ):
                check(max(plans) <= 1e-7, (file, "plan"))
            if suite == "qp":
                check(
                    0 <= int(a["solver_fallbacks"]) <= int(a["solver_calls"]) <= 300,
                    file,
                )
            vals = dict(
                iae=sum(errors),
                tv=sum(moves),
                rmse=math.sqrt(mean(e * e for e in errors)),
            )
            for key, v in vals.items():
                check(abs(v - float(a[key])) < 1e-8, (file, key, v, a[key]))
            grouped[method][case] = vals
        check(
            len(grouped) == methods and len(set().union(*grouped.values())) == cases,
            suite,
        )
        for name, records in grouped.items():
            check(len(records) == cases, name)
            yield [suite, name, cases] + [
                f"{mean(v[k] for v in records.values()):.6f}"
                for k in ("iae", "tv", "rmse")
            ]


if __name__ == "__main__":
    import sys

    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        check(hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["suite", "method", "cases", "mean_iae", "mean_tv", "mean_rmse"])
    writer.writerows(summary())
