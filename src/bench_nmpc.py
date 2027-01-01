import os, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime/matplotlib"))
import numpy as np
from plant import Plant, unorm, ynorm, uphysical
from ffdl import FFDL
from cfdl_reference import PID

P = json.loads((ROOT / "configs/nmpc/protocol.json").read_text(encoding="utf8"))
BASE = json.loads(
    (ROOT / "configs/nmpc/ffdl_inherited.json").read_text(encoding="utf8")
)
SUP = json.loads(
    (ROOT / "configs/nmpc/supervision_inherited.json").read_text(encoding="utf8")
)


def build(method, par):
    if method.startswith("NMPC"):
        from nmpc import NMPC

        return NMPC(
            **par,
            mode=(
                "matched_state_reference"
                if method == "NMPC_matched_state_reference"
                else "nominal_output"
            )
        )
    if method == "FFDL_tracking":
        return FFDL(**BASE["FFDL_QP"])
    if method == "FFDL_smooth":
        return FFDL(**(BASE["FFDL_QP"] | SUP["Fixed_lambda"]))
    return PID(**(BASE["PID"] if method == "PID_tracking" else SUP["PID_retuned"]))


def run(method, par, scenario, save=None):
    p = Plant(**{k: v for k, v in scenario.items() if k != "name"})
    c = build(method, par)
    y = p.observe()
    rows = []
    states = [p.x.copy()]
    reason = ""
    mpc = method.startswith("NMPC")
    pid = method.startswith("PID")
    for k, ref in enumerate(np.repeat(P["reference"], P["segment_steps"])):
        old_y = y
        old_R = p.x[-1]
        try:
            start = time.perf_counter()
            if method == "NMPC_matched_state_reference":
                current_alpha = (
                    p.alpha_after
                    if p.alpha_after is not None and k >= p.switch
                    else p.alpha
                )
                command = c.act(
                    y, ref, privileged_state=p.x.copy(), privileged_alpha=current_alpha
                )
            elif mpc:
                command = c.act(y, ref)
            else:
                command = c.act(float(ynorm(y)), float(ynorm(ref)))
            control_time = time.perf_counter() - start
            if not np.isfinite(command):
                raise FloatingPointError("nonfinite_command")
            y, info = p.step(float(uphysical(command)))
            executed = float(unorm(p.x[-1]))
            du = float(unorm(p.x[-1]) - unorm(old_R))
            dy = float(ynorm(y) - ynorm(old_y))
            start = time.perf_counter()
            if mpc:
                c.update(executed)
            elif pid:
                c.update(dy, executed)
            else:
                c.update(dy, du)
                c.u = executed
            control_time += time.perf_counter() - start
            rows.append(
                [
                    k + 1,
                    ref,
                    p.x[1],
                    y,
                    p.x[-1],
                    float(p.x[-1] - old_R),
                    c.phi[c.Ly] if not mpc and not pid else np.nan,
                    c.lam if not pid else np.nan,
                    c.meta["plan_violation"] if not pid else 0.0,
                    abs(executed - command),
                    c.meta["iterations"] if mpc else np.nan,
                    control_time,
                    c.meta["predicted_y1"] if mpc else np.nan,
                    c.bias if mpc else np.nan,
                    (
                        1.6
                        if method == "NMPC_nominal_output"
                        else info["alpha"] if mpc else np.nan
                    ),
                ]
            )
            states.append(p.x.copy())
            if p.failed:
                reason = p.reason
                break
        except Exception as ex:
            reason = type(ex).__name__ + ": " + str(ex)[:180]
            break
    a = np.asarray(rows) if rows else np.empty((0, 15))
    n = len(a)
    failed = bool(reason or n != 300)
    e = abs(a[:, 2] - a[:, 1]) if n else np.array([1.0])
    dR = a[:, 5] if n else np.array([0.0])
    physical = max(
        p.max_state_violation,
        float(max(0.0, max(abs(dR)) - 0.1)),
        float(max(0.0, max(a[:, 4]) - 10.0, 1.0 - min(a[:, 4]))) if n else 0.0,
    )
    out = dict(
        method=method,
        scenario=scenario["name"],
        steps=n,
        failed=failed,
        reason=reason,
        iae=float(e.sum()),
        rmse=float(np.sqrt(np.mean(e * e))),
        tv=float(abs(dR).sum()),
        score=float(
            e.sum() / (300 * 0.05) + 0.02 * np.mean((dR / 0.1) ** 2) + 1000 * failed
        ),
        max_physical_violation=physical,
        max_plan_violation=float(max(a[:, 8])) if n else 0.0,
        max_command_execution_difference=float(max(a[:, 9])) if n else 0.0,
        expected_PID_projection=pid,
        mean_control_seconds=float(np.mean(a[:, 11])) if n else None,
        mean_NLP_iterations=float(np.nanmean(a[:, 10])) if n and mpc else None,
        limit_hits=p.limit_hits,
    )
    if save:
        dest = Path(save)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest.with_suffix(".npz"), trajectory=a, states=np.array(states)
        )
        np.savetxt(
            dest.with_suffix(".csv"),
            a,
            delimiter=",",
            comments="",
            header="step,reference,true_y,measured_y,R,delta_R,input_PG,lambda,plan_violation,command_execution_difference,NLP_iterations,controller_seconds,predicted_y1,output_bias,model_alpha",
        )
    return out


def evaluate(method, par, scenarios, folder=None):
    return [
        run(method, par, s, Path(folder) / s["name"] if folder else None)
        for s in scenarios
    ]
