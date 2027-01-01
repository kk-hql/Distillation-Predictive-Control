import json
from pathlib import Path
import numpy as np
from plant import Plant, ynorm, unorm, uphysical
from ffdl import FFDL, CFDLQP, PID

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "configs/qp/protocol.json").read_text(encoding="utf8"))


def controller(method, params, u0):
    p = params.copy()
    if method == "PID":
        return PID(**p, u0=u0)
    if method.startswith("CFDL"):
        return CFDLQP(**p, u0=u0, constrained=method.endswith("QP"))
    if method == "FFDL_clip":
        p["constrained"] = False
    if method == "FFDL_no_history":
        p["use_history"] = False
    if method == "FFDL_alt_forecast":
        p["forecast"] = "hierarchical" if p["forecast"] == "hold" else "hold"
    return FFDL(**p, u0=u0)


def run(method, params, scenario, save=None):
    p = Plant(**{k: v for k, v in scenario.items() if k != "name"})
    y = p.observe()
    c = controller(method, params, float(unorm(p.x[-1])))
    refs = np.repeat(P["reference"], P["segment_steps"])
    rows = []
    predictions = []
    states = [p.x.copy()]
    requested = []
    failure = ""
    max_plan = 0.0
    max_execution = 0.0
    calls = 0
    fallbacks = 0
    for k, ref in enumerate(refs):
        z = float(ynorm(y))
        r = float(ynorm(ref))
        old_R = p.x[-1]
        old_y = y
        try:
            command = c.act(z, r)
            if not np.isfinite(command):
                raise FloatingPointError("nonfinite_command")
            if method != "PID":
                max_plan = max(max_plan, c.meta["plan_violation"])
                calls += 1
                fallbacks += int(c.meta["qp_fallback"])
                predictions.append(c.prediction.copy())
            y, info = p.step(float(uphysical(command)))
            executed = float(unorm(p.x[-1]))
            mismatch = float(abs(executed - command))
            max_execution = max(max_execution, mismatch)
            if method == "PID":
                phi = np.nan
                pred = np.nan
                dyn = np.nan
            elif method.startswith("CFDL"):
                phi = c.phi
                pred = float(c.prediction[0])
                dyn = 0.0
            else:
                phi = float(c.phi[c.Ly])
                pred = float(c.prediction[0])
                dyn = float(c.phi[0])
            rows.append(
                [
                    k + 1,
                    ref,
                    p.x[1],
                    y,
                    p.x[-1],
                    info["dR"],
                    phi,
                    params.get("lam", np.nan),
                    pred,
                    info["alpha"],
                    c.meta["plan_violation"] if method != "PID" else np.nan,
                    mismatch,
                    dyn,
                ]
            )
            states.append(p.x.copy())
            requested.append(float(uphysical(command)))
            dy = float(ynorm(y) - ynorm(old_y))
            du = float(unorm(p.x[-1]) - unorm(old_R))
            if method == "PID":
                c.update(dy, executed)
            else:
                c.update(dy, du)
                c.u = executed
            if p.failed:
                failure = p.reason
                break
        except Exception as ex:
            failure = type(ex).__name__ + ": " + str(ex)[:160]
            break
    a = np.asarray(rows) if rows else np.zeros((0, 13))
    n = len(a)
    error = abs(a[:, 2] - a[:, 1]) if n else np.array([1.0])
    moves = a[:, 5] if n else np.array([0.0])
    metrics = dict(
        method=method,
        scenario=scenario["name"],
        steps=n,
        failed=bool(failure or n < 300),
        reason=failure,
        iae=float(sum(error)),
        rmse=float(np.sqrt(np.mean(error * error))),
        tv=float(sum(abs(moves))),
        score=float(
            np.mean(error / 0.05)
            + 0.02 * np.mean((moves / 0.1) ** 2)
            + 1000 * bool(failure or n < 300)
        ),
        ppd_resets=getattr(c, "resets", getattr(c, "ppd_resets", None)),
        limit_hits=p.limit_hits,
        max_state_violation=p.max_state_violation,
        max_rate_violation=float(max(0.0, max(abs(moves)) - 0.1)),
        max_amplitude_violation=(
            float(max(0.0, max(a[:, 4]) - 10.0, 1 - min(a[:, 4]))) if n else 0.0
        ),
        max_plan_violation=max_plan,
        max_normalized_plan_execution_mismatch=max_execution,
        solver_calls=calls,
        solver_fallbacks=fallbacks,
    )
    if save:
        dest = Path(save)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest.with_suffix(".npz"),
            trajectory=a,
            states=np.asarray(states),
            predictions=np.asarray(predictions),
            requested_R=requested,
        )
        np.savetxt(
            dest.with_suffix(".csv"),
            a,
            delimiter=",",
            comments="",
            header="step,reference,true_y,measured_y,R,delta_R,input_PG,lambda,predicted_z1,true_alpha,plan_violation,normalized_plan_execution_mismatch,first_output_PG",
        )
    return metrics


def evaluate(method, params, scenarios, folder=None):
    return [
        run(method, params, s, Path(folder) / s["name"] if folder else None)
        for s in scenarios
    ]
