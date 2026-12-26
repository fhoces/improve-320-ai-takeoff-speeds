"""Draw parameter sets as the report describes (rules: log/frozen.txt)."""
import numpy as np
from scipy.stats import norm
import model


def value(u, cons, best, aggr):
    """u runs from conservative (0) to aggressive (1); log-uniform on each side of the best guess."""
    sign = np.sign(best)
    lc, lb, la = np.log(abs(cons)), np.log(abs(best)), np.log(abs(aggr))
    return sign * np.exp(np.where(u < 0.5, lc + 2 * u * (lb - lc), lb + (2 * u - 1) * (la - lb)))


class Sampler:
    def __init__(self, rng_values, names, spearman, cdf, raw_signs=False):
        self.V = rng_values
        self.free = [k for k in names if not np.isnan(rng_values[k][0]) or k == "full_automation_requirements_training"]
        # parameters with three values that the printed matrix does not hold (money threshold) are independent
        self.free += [k for k, v in rng_values.items() if k not in names and not np.isnan(v[0])]
        self.x, self.p = cdf
        R = np.eye(len(self.free))
        for i, a in enumerate(self.free):
            for j, b in enumerate(self.free):
                if a in names and b in names and i != j:
                    s = spearman[names.index(a), names.index(b)]
                    if raw_signs:
                        up = [self.direction(k) for k in (a, b)]
                        s = s * up[0] * up[1]
                    R[i, j] = 2 * np.sin(np.pi * s / 6)
        self.R = R
        self.iT = self.free.index("full_automation_requirements_training")
        self.factor()

    def direction(self, k):
        if k == "full_automation_requirements_training":
            return -1
        c, _, a = self.V[k]
        return 1 if a > c else -1

    def factor(self):
        w, U = np.linalg.eigh(self.R)
        R = (U * np.clip(w, 0, None)) @ U.T
        d = np.sqrt(np.diag(R))
        R = R / d / d[:, None]
        self.load = R[:, self.iT]                                     # on the training requirement
        rest = R - np.outer(self.load, self.load)
        w, U = np.linalg.eigh(rest)
        self.root = U * np.sqrt(np.clip(w, 0, None))

    def draw(self, g, zT):
        z = np.outer(zT, self.load) + g.standard_normal((len(zT), len(self.free))) @ self.root.T
        z[:, self.iT] = zT
        return norm.cdf(z)

    def params(self, u, fixed):
        n = len(u)
        P = {}
        for k, (c, b, a) in self.V.items():
            if k == "full_automation_requirements_training":
                q = 1 - u[:, self.iT]
                i = np.clip(np.searchsorted(self.p, q, side="left"), 1, len(self.p) - 1)
                p0, p1 = self.p[i - 1], self.p[i]
                t = np.where(p1 > p0, (q - p0) / np.where(p1 > p0, p1 - p0, 1), 1.0)
                P[k] = 10 ** (self.x[i - 1] + np.clip(t, 0, 1) * (self.x[i] - self.x[i - 1]))
                P[k] = np.where(q > self.p[-1], 1e100, P[k])          # no amount of the distribution is enough
            elif k in self.free and k not in fixed:
                P[k] = value(u[:, self.free.index(k)], c, b, a)
            else:
                P[k] = np.full(n, b)
        return P


def accepted_draws(S, n, seed, shape, per_year, fixed=(), resample=True, rounds=200, limit=(0.01, 0.05), **kw):
    """n draws; all but the training requirement are drawn again until 2022 automation is within the limits."""
    g = np.random.default_rng(seed)
    zT = g.standard_normal(n)
    todo, P, tries = np.arange(n), None, 0
    while len(todo) and tries < (rounds if resample else 1):
        Q = S.params(S.draw(g, zT[todo]), fixed)
        Q["full_automation_requirements_runtime"] = per_year(Q["full_automation_requirements_runtime"])
        if P is None:
            P = {k: v.copy() for k, v in Q.items()}
        else:
            for k in P:
                P[k][todo] = Q[k]
        if resample:
            a, b = model.automated_at_start(Q, shape, **kw)
            todo = todo[(a > limit[0] + 1e-9) | (b > limit[1] + 1e-9)]
        else:
            todo = todo[:0]
        tries += 1
        if tries == 1:
            first = len(todo)
    keep = np.setdiff1d(np.arange(n), todo)
    return {k: v[keep] for k, v in P.items()}, {"drawn": n, "redrawn at least once": first, "left out": len(todo)}
