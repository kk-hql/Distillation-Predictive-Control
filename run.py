"""Run one test or a batch. Never overwrite archived data."""

import argparse, csv, hashlib, json, sys, types, importlib, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HASHES = {
    "base_environment.py": "0a59c648f70464db73d016797ee112fe2c9b47605c1d039265cac98eef772314",
    "distillation.py": "d1fb29b60e2c453962373141daaaf0ad735525810e5d0426dcd8424e38b82555",
}


def attach(folder):
    for file, expected in HASHES.items():
        path = folder / file
        if not path.is_file():
            raise SystemExit(f"Missing {file} in --environment")
        raw = path.read_bytes()
        if not any(
            hashlib.sha256(x).hexdigest() == expected
            for x in (
                raw,
                raw.replace(b"\r\n", b"\n"),
                raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"),
            )
        ):
            raise SystemExit(f"Unexpected model version: {file}. Check pinned commit.")
    env = types.ModuleType("epelrl_environment")
    env.__path__ = [str(folder.resolve())]
    sys.modules[env.__name__] = env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["qp", "nmpc"])
    parser.add_argument("method", help="method or all")
    parser.add_argument("scenario", help="scenario or all")
    parser.add_argument("--environment", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="New CSV of replay metrics")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    attach(args.environment)
    with (ROOT / "data" / args.suite / "metrics.csv").open() as f:
        records = [
            r
            for r in csv.DictReader(f)
            if args.method in ("all", r["method"])
            and args.scenario in ("all", r["scenario"])
        ]
    if not records:
        parser.error("Unknown method or scenario. See metrics.csv")
    if args.check_only:
        print("Model hashes OK. Cases:", len(records))
        return
    sys.path.insert(0, str(ROOT / "src"))
    bench = importlib.import_module("bench_" + args.suite)
    cfg = json.loads(
        (
            ROOT
            / "configs"
            / args.suite
            / ("selected.json" if args.suite == "qp" else "selected_mpc.json")
        ).read_text()
    )
    logs = []
    for row in records:
        method = row["method"]
        case = next(s for s in bench.P["test"] if s["name"] == row["scenario"])
        if args.suite == "qp":
            key = method.split("_")[0]
            params = cfg[key if key == "PID" else key + "_QP"]
        else:
            params = cfg if method.startswith("NMPC") else {}
        res = bench.run(method, params, case)
        if res["failed"]:
            raise RuntimeError(res)
        log = {k: res[k] for k in ["method", "scenario", "steps", "iae", "tv", "rmse"]}
        log.update({k + "_diff": res[k] - float(row[k]) for k in ("iae", "tv", "rmse")})
        log["match"] = all(abs(log[k + "_diff"]) < 1e-6 for k in ("iae", "tv", "rmse"))
        print(json.dumps(log, default=str), flush=True)
        logs.append(log)
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.DictWriter(f, logs[0])
            writer.writeheader()
            writer.writerows(logs)
    if not all(r["match"] for r in logs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
