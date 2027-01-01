"""Thin adapter around the frozen epelRL 32-composition distillation ODE.

R is the actual reflux ratio. A requested next R is rate-limited, and the
original ODE integrates a linear R ramp over dt=1 in source-model time units.
CFDL input u=(R-3)/3; delta-u is the executed endpoint R increment / 3.
No post-integration state clipping, random state kicks or skipped final step.
The source RHS fmax lower guards are retained, including R>=1.
"""

from pathlib import Path
import sys
import numpy as np
import casadi as ca

ROOT = Path(__file__).resolve().parents[1]


_ENV = None
_INT = None


def source():
    global _ENV, _INT
    if _ENV is None:
        from epelrl_environment.distillation import DISTILLATION

        _ENV = DISTILLATION(
            dict(need_derivs=False, need_noise_derivs=False, need_deriv_inverse=False)
        )
        dae = {
            "x": _ENV.state_var,
            "p": ca.vertcat(
                _ENV.action_var,
                _ENV.param_mu_var,
                _ENV.param_sigma_var,
                _ENV.param_epsilon_var,
            ),
            "ode": _ENV.f_sym,
        }
        _INT = ca.integrator(
            "screening_I",
            "cvodes",
            dae,
            0.0,
            1.0,
            {"abstol": 1e-10, "reltol": 1e-9, "max_num_steps": 10000},
        )
    return _ENV, _INT


class Plant:
    dt = 1.0
    rate = 0.1
    rmin = 1.0
    rmax = 10.0

    def __init__(self, alpha=1.6, noise=0.0, seed=0, alpha_after=None, switch=150):
        self.env, self.integrator = source()
        self.x = self.env.x0.reshape(-1).copy()
        self.alpha = alpha
        self.alpha_after = alpha_after
        self.switch = switch
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.k = 0
        self.failed = False
        self.reason = ""
        self.limit_hits = 0
        self.max_state_violation = 0.0

    def observe(self):
        return float(self.x[1] + self.noise * self.rng.normal())

    def step(self, requested_R):
        old = self.x.copy()
        next_R = float(
            np.clip(
                requested_R,
                max(self.rmin, old[-1] - self.rate),
                min(self.rmax, old[-1] + self.rate),
            )
        )
        self.limit_hits += int(abs(next_R - requested_R) > 1e-9)
        applied_dR = next_R - old[-1]
        alpha = (
            self.alpha_after
            if self.alpha_after is not None and self.k >= self.switch
            else self.alpha
        )
        scaled = self.env.scale(old.reshape(-1, 1), self.env.xmin, self.env.xmax)
        scaled_action = self.env.scale(
            np.array([[applied_dR]]), self.env.umin, self.env.umax
        ).item()
        try:
            out = self.integrator(x0=scaled, p=[scaled_action, alpha, 0.0, 0.0])
            self.x = self.env.descale(
                out["xf"].full(), self.env.xmin, self.env.xmax
            ).reshape(-1)
            if not np.isfinite(self.x).all():
                raise FloatingPointError("nonfinite_state")
            v = max(0.0, float(-np.min(self.x[1:-1])), float(np.max(self.x[1:-1]) - 1))
            self.max_state_violation = max(self.max_state_violation, v)
            if v > 1e-7 or abs(self.x[-1] - next_R) > 1e-6:
                raise FloatingPointError("physical_state_or_actuator_violation")
        except Exception as ex:
            self.x = old
            self.failed = True
            self.reason = str(ex)[:160]
        self.k += 1
        return self.observe(), dict(
            R=float(self.x[-1]),
            dR=applied_dR,
            alpha=alpha,
            failed=self.failed,
            reason=self.reason,
        )


def ynorm(y):
    return (np.asarray(y) - 0.9) / 0.05


def unorm(R):
    return (np.asarray(R) - 3.0) / 3.0


def uphysical(u):
    return 3.0 + 3.0 * np.asarray(u)
