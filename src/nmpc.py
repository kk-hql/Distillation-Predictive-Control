"""do-mpc nonlinear baseline on the unchanged epelRL ODE.

Architecture reference: pc-gym oracle.py and official do-mpc MPC tutorial.
Nominal output-feedback mode propagates a nominal shadow model and corrects
an additive output bias; it never receives true tray states or true alpha.
Matched-state mode is explicitly an information-rich reference, not the
same-information comparison and not a proven global optimum.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime/matplotlib"))
import numpy as np
import casadi as ca
import do_mpc
from plant import source, unorm

_CACHE = {}


def physical_rhs():
    env, _ = source()
    s = ca.SX.sym("s", 33)
    v = ca.SX.sym("v")
    alpha = ca.SX.sym("alpha")
    full = ca.vertcat(-1.0, 2 * s[:32] - 1.0, 2 * (3 + 3 * s[32] - 1) / 9 - 1)
    dx = env.f_fnc(full, 30 * v, alpha, 0.0, 0.0)
    return ca.Function(
        "distill_physical_rhs",
        [s, v, alpha],
        [ca.vertcat(0.5 * dx[1:33], 1.5 * dx[-1])],
    )


def shadow_step(s, v, alpha):
    env, integrator = source()
    x = np.r_[0.0, s[:32], 3 + 3 * s[32]].reshape(-1, 1)
    scaled = env.scale(x, env.xmin, env.xmax)
    out = integrator(x0=scaled, p=[30 * v, alpha, 0.0, 0.0])
    physical = env.descale(out["xf"].full(), env.xmin, env.xmax).reshape(-1)
    return np.r_[physical[1:33], unorm(physical[-1])]


class NMPCSolver:
    def __init__(self, horizon, collocation_deg=3):
        rhs = physical_rhs()
        model = do_mpc.model.Model("continuous")
        s = model.set_variable("_x", "s", shape=(33, 1))
        v = model.set_variable("_u", "v")
        alpha = model.set_variable("_p", "alpha")
        r = model.set_variable("_p", "reference")
        bias = model.set_variable("_p", "bias")
        lam = model.set_variable("_p", "lambda")
        model.set_rhs("s", rhs(s, v, alpha))
        model.setup()
        m = do_mpc.controller.MPC(model)
        m.set_param(
            n_horizon=int(horizon),
            t_step=1.0,
            n_robust=0,
            store_full_solution=True,
            state_discretization="collocation",
            collocation_type="radau",
            collocation_deg=collocation_deg,
            collocation_ni=1,
            nlpsol_opts={
                "ipopt.print_level": 0,
                "print_time": False,
                "ipopt.sb": "yes",
                "ipopt.max_iter": 80,
                "ipopt.tol": 1e-7,
                "ipopt.constr_viol_tol": 1e-8,
                "ipopt.bound_relax_factor": 0.0,
                "ipopt.warm_start_init_point": "yes",
            },
        )
        tracking = ((s[0] + bias - r) / 0.05) ** 2
        m.set_objective(lterm=tracking + lam * v * v, mterm=tracking)
        m.set_rterm(v=0.0)
        m.bounds["lower", "_u", "v"] = -0.1 / 3
        m.bounds["upper", "_u", "v"] = 0.1 / 3
        m.bounds["lower", "_x", "s"] = np.r_[np.zeros(32), (1 - 3) / 3].reshape(-1, 1)
        m.bounds["upper", "_x", "s"] = np.r_[np.ones(32), (10 - 3) / 3].reshape(-1, 1)
        self.values = dict(alpha=1.6, reference=0.91, bias=0.0, **{"lambda": 1.0})
        template = m.get_p_template(1)

        def parameters(_time):
            for key, value in self.values.items():
                template["_p", 0, key] = value
            return template

        m.set_p_fun(parameters)
        m.setup()
        self.m = m

    def reset(self, s):
        self.m.reset_history()
        self.m.x0 = np.asarray(s).reshape(-1, 1)
        self.m.u0 = 0.0
        self.m.set_initial_guess()

    def act(self, s, reference, lam, bias, alpha):
        self.values.update(
            alpha=float(alpha),
            reference=float(reference),
            bias=float(bias),
            **{"lambda": float(lam)}
        )
        v = float(self.m.make_step(np.asarray(s).reshape(-1, 1)).item())
        stats = self.m.solver_stats
        if not stats["success"]:
            raise RuntimeError("NMPC_" + str(stats.get("return_status")))
        X = np.asarray(self.m.data.prediction(("_x", "s")))[:, :, 0]
        V = np.asarray(self.m.data.prediction(("_u", "v"))).reshape(-1)
        violation = float(
            max(
                0.0,
                max(abs(V)) - 0.1 / 3,
                np.max(X[-1]) - (10 - 3) / 3,
                (1 - 3) / 3 - np.min(X[-1]),
                -np.min(X[:32]),
                np.max(X[:32]) - 1,
            )
        )
        if violation > 1e-7:
            raise RuntimeError("NMPC_plan_violation")
        return v, dict(
            plan_violation=violation,
            iterations=int(stats["iter_count"]),
            predicted_y1=float(X[0, 1] + bias),
        )


class NMPC:
    def __init__(self, horizon=20, lam=10.0, bias_gain=0.2, mode="nominal_output"):
        self.horizon = int(horizon)
        self.lam = lam
        self.bias_gain = bias_gain
        self.mode = mode
        key = self.horizon
        if key not in _CACHE:
            _CACHE[key] = NMPCSolver(key)
        self.solver = _CACHE[key]
        env, _ = source()
        self.shadow = np.r_[env.x0.reshape(-1)[1:33], 0.0]
        self.bias = 0.0
        self.u = 0.0
        self.solver.reset(self.shadow)

    def act(self, y, reference, privileged_state=None, privileged_alpha=None):
        if self.mode == "nominal_output":
            if privileged_state is not None or privileged_alpha is not None:
                raise ValueError("Main baseline must not receive privileged data")
            s = self.shadow.copy()
            s[-1] = self.u
            alpha = 1.6
            self.bias += self.bias_gain * (y - s[0] - self.bias)
        elif self.mode == "matched_state_reference":
            if privileged_state is None or privileged_alpha is None:
                raise ValueError("Reference requires declared extra information")
            s = np.r_[privileged_state[1:33], unorm(privileged_state[-1])]
            alpha = privileged_alpha
            self.bias = 0.0
        else:
            raise ValueError(self.mode)
        move, self.meta = self.solver.act(s, reference, self.lam, self.bias, alpha)
        return float(self.u + move)

    def update(self, executed_u):
        move = executed_u - self.u
        if self.mode == "nominal_output":
            self.shadow = shadow_step(self.shadow, move, 1.6)
        self.u = float(executed_u)
        self.shadow[-1] = self.u
