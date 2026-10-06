"""Minimal (mu/mu_w, lambda)-CMA-ES (Hansen 2016 tutorial defaults), maximizing.

Kept dependency-free (numpy only) and JSON-serializable so a tuning run can be
saved after every generation and resumed exactly. Supports injecting given
points (e.g. reference weights) in place of samples, with the Mahalanobis
step clipped as in Hansen's "injecting solutions" note.
"""
from __future__ import annotations

import math

import numpy as np


class CMAES:
    def __init__(self, mean, sigma, lam=None, seed=0):
        self.n = n = len(mean)
        self.mean = np.asarray(mean, dtype=float)
        self.sigma = float(sigma)
        self.lam = lam or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + .5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mueff = 1 / np.sum(self.weights ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.generation = 0
        self.rng = np.random.default_rng(seed)

    # ----- linear algebra -----
    def _eig(self):
        C = (self.C + self.C.T) / 2
        d2, B = np.linalg.eigh(C)
        d = np.sqrt(np.maximum(d2, 1e-20))
        return B, d

    def ask(self, inject=()):
        """lambda points; the first ``len(inject)`` are the injected ones (clipped)."""
        B, d = self._eig()
        points = []
        for i in range(self.lam):
            if i < len(inject):
                y = (np.asarray(inject[i], dtype=float) - self.mean) / self.sigma
                # Clip the Mahalanobis length so an injected point cannot dominate the update.
                inv_sqrt = B @ np.diag(1 / d) @ B.T
                length = np.linalg.norm(inv_sqrt @ y)
                limit = self.chin + 2 * math.sqrt(2)
                if length > limit:
                    y = y * (limit / length)
                points.append(self.mean + self.sigma * y)
            else:
                z = self.rng.standard_normal(self.n)
                points.append(self.mean + self.sigma * (B @ (d * z)))
        return points

    def tell(self, points, fitness):
        """Update from ``points`` (as evaluated) and their fitness (higher is better)."""
        if len(points) != self.lam or len(fitness) != self.lam:
            raise ValueError("tell needs exactly lambda points and fitness values")
        order = np.argsort(-np.asarray(fitness, dtype=float), kind="stable")
        Y = np.array([(np.asarray(points[i]) - self.mean) / self.sigma for i in order[:self.mu]])
        yw = self.weights @ Y
        B, d = self._eig()
        inv_sqrt = B @ np.diag(1 / d) @ B.T
        old = self.mean
        self.mean = old + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (inv_sqrt @ yw)
        self.generation += 1
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.generation))
                < (1.4 + 2 / (self.n + 1)) * self.chin)
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = sum(w * np.outer(y, y) for w, y in zip(self.weights, Y))
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))

    # ----- persistence -----
    def state(self):
        return dict(n=self.n, mean=self.mean.tolist(), sigma=self.sigma, lam=self.lam, pc=self.pc.tolist(),
                    ps=self.ps.tolist(), C=self.C.tolist(), generation=self.generation,
                    rng=self.rng.bit_generator.state)

    @classmethod
    def from_state(cls, s):
        es = cls(s["mean"], s["sigma"], s["lam"])
        es.pc, es.ps, es.C = np.array(s["pc"]), np.array(s["ps"]), np.array(s["C"])
        es.generation = s["generation"]
        es.rng.bit_generator.state = s["rng"]
        return es
