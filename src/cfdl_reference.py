"""CFDL-MFAPC port of Sohrab Rezaei's MIT-licensed MFAPC.m.

Upstream: ICCIA 2023, DOI 10.1109/ICCIA61416.2023.10506351,
commit 12dbfdd234baba394375eefe7137d3916ededbeb. See references/CFDL-MIT-LICENSE.
The calibration uses the original parameters and unscaled angles/torque.
Distillation uses explicit I/O normalization and shared actuator projection.
"""

from collections import deque
import numpy as np


class CFDLMFAPC:
    def __init__(
        self,
        horizon=5,
        lam=0.37,
        eta=1.0,
        mu=1.0,
        phi0=0.1,
        sigma=0.5,
        order=4,
        theta_limit=2.0,
        eps=1e-5,
        forecast=True,
        u0=0.0,
    ):
        self.N = int(horizon)
        self.lam = float(lam)
        self.eta = eta
        self.mu = mu
        self.phi0 = phi0
        self.sigma = sigma
        self.order = order
        self.theta_limit = theta_limit
        self.eps = eps
        self.forecast = forecast
        self.phi = phi0
        self.hist = deque([phi0] * order, maxlen=order)
        self.theta = np.full(order, 0.7 / order)
        self.theta0 = self.theta.copy()
        self.u = u0
        self.ppd_resets = 0
        self.theta_resets = 0

    def update(self, dy, du):
        self.phi += self.eta * du * (dy - self.phi * du) / (self.mu + du * du)
        if (
            abs(self.phi) < self.eps
            or abs(du) < self.eps
            or np.sign(self.phi) != np.sign(self.phi0)
        ):
            self.phi = self.phi0
            self.ppd_resets += 1
        ph = np.asarray(list(self.hist)[::-1])
        self.theta += ph / (self.sigma + ph @ ph) * (self.phi - ph @ self.theta)
        if np.linalg.norm(self.theta) >= self.theta_limit:
            self.theta = self.theta0.copy()
            self.theta_resets += 1
        self.hist.append(self.phi)

    def matrix(self):
        ph = [self.phi]
        history = list(self.hist)
        for _ in range(self.N):
            p = float(self.theta @ np.asarray(history[-self.order :][::-1]))
            if np.sign(p) != np.sign(self.phi0) or abs(p) < self.eps:
                p = self.phi0
            ph.append(p)
            history.append(p)
        if not self.forecast:
            ph = [self.phi] * (self.N + 1)
        self.future_phi = np.array(ph)
        return np.tril(np.tile(np.asarray(ph[: self.N]), (self.N, 1)))

    def act(self, y, reference, lam=None):
        ref = np.broadcast_to(np.asarray(reference, dtype=float), (self.N,))
        A = self.matrix()
        weight = self.lam if lam is None else float(lam)
        self.moves = np.linalg.solve(A.T @ A + weight * np.eye(self.N), A.T @ (ref - y))
        self.prediction = y + A @ self.moves
        return float(self.u + self.moves[0])


class PID:
    """Positional PID with derivative filtering and executed-input antiwindup."""

    def __init__(self, kp, ki, kd, filter_alpha=0.4, u0=0.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.filter_alpha = filter_alpha
        self.integral = u0
        self.dy = 0.0
        self.last_request = u0

    def act(self, y, reference):
        e = float(reference - y)
        self.trial = self.integral + self.ki * e
        self.last_request = self.trial + self.kp * e - self.kd * self.dy
        return self.last_request

    def update(self, dy, actual_u):
        self.dy = (1 - self.filter_alpha) * self.dy + self.filter_alpha * dy
        self.integral = self.trial + 0.3 * (actual_u - self.last_request)
