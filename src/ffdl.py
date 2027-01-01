"""Literature-mapped FFDL predictor and explicit input-constrained extension.

Sources: arXiv:1910.08321 Eqs (3)-(13); Entropy 2022,24,163 Eqs (12)-(13).
See docs/method.md for approximations and local extensions.
No process equations or hidden physical parameters enter these controllers.
"""

import numpy as np
import casadi as ca
from scipy.optimize import minimize, Bounds, LinearConstraint
from cfdl_reference import CFDLMFAPC, PID

_SOLVERS = {}


def solve_moves(f, G, reference, lam, u, constrained=True, warm=None):
    n = G.shape[1]
    target = np.broadcast_to(np.asarray(reference, dtype=float), f.shape)
    H = G.T @ G + lam * np.eye(n)
    q = G.T @ (f - target)
    if not np.isfinite(H).all() or not np.isfinite(q).all():
        raise FloatingPointError("nonfinite_predictive_problem")
    fallback = False
    if not constrained:
        moves = np.linalg.solve(H, -q)
        iterations = 0
    else:
        if n not in _SOLVERS:
            qp = dict(h=ca.Sparsity.dense(n, n), a=ca.Sparsity.dense(n, n))
            _SOLVERS[n] = ca.conic(
                "reflux_qp_" + str(n),
                "qrqp",
                qp,
                dict(
                    print_header=False,
                    print_info=False,
                    print_iter=False,
                    error_on_fail=False,
                    constr_viol_tol=1e-9,
                    dual_inf_tol=1e-8,
                    max_iter=100,
                ),
            )
        A = np.tril(np.ones((n, n)))
        solver = _SOLVERS[n]
        scale = max(
            1.0, float(np.linalg.norm(H, np.inf)), float(np.linalg.norm(q, np.inf))
        )
        out = solver(
            h=2 * H / scale,
            g=2 * q / scale,
            a=A,
            lbx=-0.1 / 3,
            ubx=0.1 / 3,
            lba=(1 - 3) / 3 - u,
            uba=(10 - 3) / 3 - u,
            x0=np.zeros(n) if warm is None else warm,
        )
        stats = solver.stats()
        if not stats.get("success", False):
            # Same strictly convex QP, independent numerical solver. Record its use.
            fallback = True
            other = minimize(
                lambda v: float((v @ H @ v + 2 * q @ v) / scale),
                np.zeros(n),
                jac=lambda v: 2 * (H @ v + q) / scale,
                method="SLSQP",
                bounds=Bounds(-0.1 / 3, 0.1 / 3),
                constraints=[LinearConstraint(A, (1 - 3) / 3 - u, (10 - 3) / 3 - u)],
                options=dict(ftol=1e-11, maxiter=200),
            )
            if not other.success:
                raise RuntimeError("QP_both_solvers_failed: " + other.message)
            moves = other.x
            iterations = int(other.nit)
        else:
            moves = np.asarray(out["x"]).reshape(-1)
            iterations = int(stats.get("iter_count", 0))
    violation = float(
        max(
            0.0,
            np.max(abs(moves)) - 0.1 / 3,
            np.max(u + np.cumsum(moves)) - (10 - 3) / 3,
            (1 - 3) / 3 - np.min(u + np.cumsum(moves)),
        )
    )
    if constrained and violation > 1e-7:
        raise RuntimeError("QP_plan_constraint_violation")
    return moves, dict(
        qp_iterations=iterations, plan_violation=violation, qp_fallback=fallback
    )


def lift_prediction(phi_sequence, y, dy_history, du_history, Nu):
    """Build y_future=f+G*delta_U by affine coefficient propagation, Eq (5)-(8)."""
    Ly = len(dy_history)
    Lu = len(du_history) + 1
    N = len(phi_sequence)
    dy = np.zeros((Ly, Nu + 1))
    du = np.zeros((Lu - 1, Nu + 1))
    if Ly:
        dy[:, 0] = dy_history
    if Lu > 1:
        du[:, 0] = du_history
    output = np.zeros(Nu + 1)
    output[0] = y
    rows = []
    for h, phi in enumerate(phi_sequence):
        move = np.zeros(Nu + 1)
        if h < Nu:
            move[h + 1] = 1.0
        new_dy = (phi[:Ly] @ dy if Ly else np.zeros(Nu + 1)) + phi[Ly] * move
        if Lu > 1:
            new_dy += phi[Ly + 1 :] @ du
        output = output + new_dy
        rows.append(output.copy())
        if Ly:
            dy = np.vstack([new_dy, dy[:-1]])
        if Lu > 1:
            du = np.vstack([move, du[:-1]])
    M = np.asarray(rows)
    return M[:, 0], M[:, 1:]


class FFDL:
    def __init__(
        self,
        Ly=1,
        Lu=1,
        horizon=15,
        Nu=3,
        lam=0.1,
        eta=0.5,
        mu=0.001,
        pole=0.85,
        b0=0.1,
        forecast="hold",
        constrained=True,
        u0=0.0,
        eps=1e-8,
        use_history=True,
    ):
        self.Ly = int(Ly)
        self.Lu = int(Lu)
        self.N = int(horizon)
        self.Nu = int(Nu)
        assert self.Nu <= self.N and self.Ly >= 1 and self.Lu >= 1
        self.lam = lam
        self.eta = eta
        self.mu = mu
        self.forecast = forecast
        self.eps = eps
        self.phi0 = np.r_[-np.poly([pole] * self.Ly)[1:], b0, np.zeros(self.Lu - 1)]
        self.phi = self.phi0.copy()
        self.dy = np.zeros(self.Ly)
        self.du = np.zeros(self.Lu - 1)
        self.phi_history = np.tile(self.phi, (4, 1))
        self.theta = np.full((4, len(self.phi)), 0.7 / 4)
        self.u = u0
        self.constrained = constrained
        self.resets = 0
        self.warm = None
        self.use_history = use_history

    def sequence(self):
        if self.forecast == "hold":
            return np.tile(self.phi, (self.N, 1))
        history = list(self.phi_history)
        seq = [self.phi.copy()]
        for _ in range(self.N - 1):
            nxt = np.sum(self.theta * np.asarray(history[-4:][::-1]), axis=0)
            if (
                np.sign(nxt[self.Ly]) != np.sign(self.phi0[self.Ly])
                or abs(nxt[self.Ly]) < self.eps
            ):
                nxt[self.Ly] = self.phi0[self.Ly]
            if not np.isfinite(nxt).all() or max(abs(nxt)) > 1e6:
                raise FloatingPointError("PG_forecast_overflow")
            seq.append(nxt)
            history.append(nxt)
        return np.asarray(seq)

    def predict(self, y):
        sequence = self.sequence()
        if not self.use_history:
            sequence[:, : self.Ly] = 0.0
        return lift_prediction(sequence, y, self.dy, self.du, self.Nu)

    def act(self, y, reference):
        self.free, self.G = self.predict(y)
        self.moves, self.meta = solve_moves(
            self.free, self.G, reference, self.lam, self.u, self.constrained, self.warm
        )
        self.prediction = self.free + self.G @ self.moves
        self.warm = np.r_[self.moves[1:], 0.0]
        return float(self.u + self.moves[0])

    def update(self, dy, du):
        H = np.r_[self.dy, du, self.du]
        self.phi += self.eta * H * (dy - self.phi @ H) / (self.mu + H @ H)
        if (
            np.linalg.norm(H) <= self.eps
            or np.linalg.norm(self.phi) <= self.eps
            or np.sign(self.phi[self.Ly]) != np.sign(self.phi0[self.Ly])
        ):
            self.phi = self.phi0.copy()
            self.resets += 1
        if not np.isfinite(self.phi).all() or max(abs(self.phi)) > 1e6:
            raise FloatingPointError("PG_estimation_overflow")
        ph = self.phi_history[::-1]
        self.theta += (
            ph
            * (self.phi - np.sum(ph * self.theta, axis=0))
            / (0.5 + np.sum(ph * ph, axis=0))
        )
        bad = np.linalg.norm(self.theta, axis=0) >= 2.0
        self.theta[:, bad] = 0.7 / 4
        self.phi_history = np.vstack([self.phi_history[1:], self.phi.copy()])
        self.dy = np.r_[dy, self.dy[:-1]]
        if self.Lu > 1:
            self.du = np.r_[du, self.du[:-1]]


class CFDLQP(CFDLMFAPC):
    def __init__(self, Nu=3, constrained=True, **kwargs):
        super().__init__(**kwargs)
        self.Nu = min(Nu, self.N)
        self.constrained = constrained
        self.warm = None

    def act(self, y, reference):
        G = self.matrix()[:, : self.Nu]
        free = np.full(self.N, y)
        self.moves, self.meta = solve_moves(
            free, G, reference, self.lam, self.u, self.constrained, self.warm
        )
        self.prediction = free + G @ self.moves
        self.G = G
        self.free = free
        self.warm = np.r_[self.moves[1:], 0.0]
        return float(self.u + self.moves[0])
