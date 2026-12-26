"""The Full Takeoff Model written from the report and its posted sheets (rules: log/frozen.txt). Runs many parameter sets at once."""
import numpy as np

YEAR0, SECONDS = 2022.0, 365 * 24 * 3600.0


def ces(weight, a, b, rho):
    """[w a^rho + (1-w) b^rho]^(1/rho)"""
    return (weight * a ** rho + (1 - weight) * b ** rho) ** (1 / rho)


class Model:
    def __init__(self, P, shape, dt=0.1, N=100, penalty_inside=False, experiments="stock", tfp_rnd=True, ai_works=True):
        self.P = {k: np.asarray(v, float) for k, v in P.items()}
        self.dt, self.N, self.inside, self.exp_kind = dt, N, penalty_inside, experiments
        self.tfp_rnd, self.ai = tfp_rnd, ai_works
        p = self.P
        n = self.n = len(p["initial_gwp"])
        pts, seg = shape
        at20 = np.where(np.isclose(pts, 0.2))[0][0]
        cum = np.concatenate([[0], np.cumsum(seg)])
        rel = (cum - cum[-1]) / (cum[-1] - cum[at20])            # 0 at 100%, -1 at 20%
        frac = np.arange(1, N + 1) / N
        self.rel = np.interp(frac, pts, rel) * np.log(10)
        lt = np.log(p["full_automation_requirements_training"])[:, None]
        lr = np.log(p["full_automation_requirements_runtime"])[:, None]
        gt = np.log10(p["flop_gap_training"])[:, None] * self.rel
        gr = np.log10(p["flop_gap_runtime"])[:, None] * self.rel
        self.T = {"goods": lt + gt, "rnd": lt + gt - np.log(p["goods_vs_rnd_requirements_training"])[:, None]}
        self.R = {"goods": lr + gr, "rnd": lr + gr - np.log(p["goods_vs_rnd_requirements_runtime"])[:, None]}
        self.trade = p["runtime_training_tradeoff"][:, None]
        self.maxtr = np.log(np.where(p["runtime_training_tradeoff"] > 0, p["runtime_training_max_tradeoff"], 1.0))[:, None]
        # start values
        self.stock = p["initial_hardware_production"] * p["ratio_hardware_to_initial_hardware_production"]
        self.f = {
            "gwp": p["initial_hardware_production"] / (p["initial_gwp"] * p["initial_buyable_hardware_performance"]),
            "train": p["initial_biggest_training_run"] / self.stock,
            "Kh": p["initial_frac_capital_hardware_rnd"], "Lh": p["initial_frac_labour_hardware_rnd"],
            "Ch": p["initial_frac_compute_hardware_rnd"], "Ls": p["initial_frac_labour_software_rnd"],
            "Cs": p["initial_frac_compute_software_rnd"]}
        self.f = {k: v.copy() for k, v in self.f.items()}
        ids = {"gwp": "gwp_compute", "train": "compute_training", "Kh": "capital_hardware_rnd", "Lh": "labour_hardware_rnd",
               "Ch": "compute_hardware_rnd", "Ls": "labour_software_rnd", "Cs": "compute_software_rnd"}
        self.g0 = {k: p[f"frac_{v}_growth"] for k, v in ids.items()}
        self.g1 = {k: p[f"frac_{v}_growth_rampup"] for k, v in ids.items()}
        self.top = {k: p[f"frac_{v}_ceiling"] for k, v in ids.items()}
        self.K, self.woke, self.step = np.ones(n), np.zeros(n, bool), 0
        lam = p["rnd_parallelization_penalty"]
        self.rh, self.rs = p["hardware_returns"] / lam, p["software_returns"] / lam
        self.gh0 = p["hardware_returns"] * p["ratio_initial_to_cumulative_input_hardware_rnd"]
        self.lnH0 = np.log(p["initial_buyable_hardware_performance"]) + self.gh0 * p["hardware_delay"]
        self.lnH, self.lnS = self.lnH0.copy(), np.zeros(n)
        self.histH = [self.lnH0.copy()]
        # weights from the initial shares, with no task automated
        L, C = p["initial_population"], self.stock
        self.w = {}
        pools = {"goods": (L * (1 - self.f["Lh"] - self.f["Ls"]), C * self.compute_goods(), "goods", p["initial_compute_share_goods"]),
                 "hw": (L * self.f["Lh"], C * self.f["Ch"], "rnd", p["initial_compute_share_rnd"]),
                 "sw": (L * self.f["Ls"], C * self.f["Cs"], "rnd", p["initial_compute_share_rnd"])}
        cog0 = {}
        for k, (l, c, kind, share) in pools.items():
            psi = p[f"labour_substitution_{kind}"]
            ratio = share / (1 - share) * N * (l / N) ** psi / c ** psi          # b0 / b1
            b1 = 1 / (N + ratio)
            self.w[k] = (ratio * b1, b1)
            cog0[k] = (ratio * b1 * c ** psi + b1 * N ** (1 - psi) * l ** psi) ** (1 / psi)

        def weight(share_first, a, b, rho):          # share_first = w a^rho / (w a^rho + (1-w) b^rho)
            q = share_first / (1 - share_first) * (b / a) ** rho
            return q / (1 + q)
        lamin = lam if self.inside else 1.0
        self.ag = weight(1 - p["initial_cognitive_share_goods"], 1 - self.f["Kh"], cog0["goods"], p["capital_substitution_goods"])
        self.scale = p["initial_gwp"] / ces(self.ag, 1 - self.f["Kh"], cog0["goods"], p["capital_substitution_goods"])
        self.ah = weight(1 - p["initial_cognitive_share_hardware_rnd"], self.f["Kh"] ** lamin, cog0["hw"] ** lamin, p["capital_substitution_rnd"])
        e0 = self.experiments()
        self.as_ = weight(p["initial_experiment_share_software_rnd"], e0 ** lamin, cog0["sw"] ** lamin, p["research_experiments_substitution_software"])
        self.Ih0, self.Is0 = self.inputs(cog0)
        self.Qh = self.Ih0 / (p["ratio_initial_to_cumulative_input_hardware_rnd"] * lam)
        self.Qs = self.Is0 / (p["ratio_initial_to_cumulative_input_software_rnd"] * lam)

    def tfp(self):
        return np.exp(self.P["tfp_growth"] * self.step * self.dt)

    def compute_goods(self):
        return 1 - self.f["Ch"] - self.f["Cs"] - self.f["train"]

    def experiments(self):
        e = self.stock if self.exp_kind == "stock" else self.stock * self.f["Cs"]
        return e ** self.P["compute_software_rnd_experiments_efficiency"]

    def inputs(self, cog):
        """Effective R&D inputs, already raised to the parallelization penalty."""
        p, lam = self.P, self.P["rnd_parallelization_penalty"]
        a = self.tfp() if self.tfp_rnd else 1.0
        kh, e = self.K * self.f["Kh"], self.experiments()
        rh, rs = p["capital_substitution_rnd"], p["research_experiments_substitution_software"]
        if self.inside:
            return a ** lam * ces(self.ah, kh ** lam, cog["hw"] ** lam, rh), a ** lam * ces(self.as_, e ** lam, cog["sw"] ** lam, rs)
        return (a * ces(self.ah, kh, cog["hw"], rh)) ** lam, (a * ces(self.as_, e, cog["sw"], rs)) ** lam

    def run_size(self):
        return np.log(self.f["train"] * self.stock) + self.lnS

    def efficiency(self, kind):
        """log of workers replaced by one FLOP/year on each task, and which tasks are possible."""
        gap = self.T[kind] - self.run_size()[:, None]
        on = self.trade > 0
        extra = np.where(on, self.trade, 0) * np.clip(gap, -self.maxtr, self.maxtr)
        can = np.where(on, gap <= self.maxtr + 1e-9, gap <= 1e-9)
        return -(self.R[kind] + extra), can

    def automate(self):
        """Cognitive output of the three pools and number of tasks automated in goods and in R&D."""
        p, N = self.P, self.N
        L = p["initial_population"] * np.exp(p["labour_growth"] * self.step * self.dt)
        C = self.stock * np.exp(self.lnS)
        pools = {"goods": (L * (1 - self.f["Lh"] - self.f["Ls"]), C * self.compute_goods(), "goods"),
                 "hw": (L * self.f["Lh"], C * self.f["Ch"], "rnd"), "sw": (L * self.f["Ls"], C * self.f["Cs"], "rnd")}
        cog, count, cache, outs = {}, {}, {}, {}
        left = N - np.arange(N)                       # tasks not yet automated, the task itself included
        for name, (l, c, kind) in pools.items():
            psi = p[f"labour_substitution_{kind}"]
            if kind not in cache:
                eta, can = self.efficiency(kind)
                e = np.exp(eta * (psi / (1 - psi))[:, None]) * can
                cache[kind] = (eta, can, e, np.cumsum(e, axis=1))
            eta, can, e, cume = cache[kind]
            b0, b1 = self.w[name]
            w0, w1 = b0 ** (1 / (1 - psi)), b1 ** (1 / (1 - psi))
            W = w0[:, None] + w1[:, None] * cume
            if kind not in outs:
                outs[kind] = np.exp(eta) * e
            out = outs[kind] * (w1 * c)[:, None] / W          # output of task k by compute with tasks 1..k automated
            ok = can & (out >= l[:, None] / left)
            k = np.where(ok.any(1), N - np.argmax(ok[:, ::-1], axis=1), 0)
            count[name] = k
            if not self.ai:
                k = np.zeros_like(k)
            Wk = np.where(k > 0, W[np.arange(self.n), np.maximum(k, 1) - 1], w0)
            cog[name] = (c ** psi * Wk ** (1 - psi) + b1 * (N - k) ** (1 - psi) * l ** psi) ** (1 / psi)
        return cog, count["goods"], count["hw"]

    def buyable(self):
        x = self.step - self.P["hardware_delay"] / self.dt
        H = np.array(self.histH) if len(self.histH) < 40 else np.array(self.histH[-40:])
        off = len(self.histH) - len(H)
        i = np.clip(np.floor(x).astype(int), 0, self.step)
        j = np.minimum(i + 1, self.step)
        r = np.arange(self.n)
        inside = H[i - off if off else i, r] if not off else H[np.maximum(i - off, 0), r]
        nxt = H[np.maximum(j - off, 0), r]
        v = inside + np.clip(x - i, 0, 1) * (nxt - inside)
        return np.where(x < 0, self.lnH0 + self.gh0 * x * self.dt, v)

    def advance(self):
        """Record the state of this step, then move to the next one."""
        p, dt, f = self.P, self.dt, self.f
        cog, kg, kr = self.automate()
        Y = self.tfp() * self.scale * ces(self.ag, self.K * (1 - f["Kh"]), cog["goods"], p["capital_substitution_goods"])
        if self.step == 0:
            self.save = p["initial_capital_growth"] / Y
        Ih, Is = self.inputs(cog)
        lnHb = self.buyable()
        rec = {"goods": kg / self.N, "rnd": kr / self.N, "run": self.run_size(), "gwp": Y, "H": lnHb, "S": self.lnS.copy(),
               "train": f["train"].copy(), "fgwp": f["gwp"].copy(), "K": self.K.copy(), "stock": self.stock.copy()}
        self.woke = self.woke | (kg / self.N >= p["rampup_trigger"] - 1e-12)
        dear = (f["train"] * f["gwp"] * Y >= p["money_cap_training_before_wakeup"]) & ~self.woke
        self.stock = self.stock + dt * (f["gwp"] * Y * np.exp(lnHb) - p["compute_depreciation"] * self.stock)
        self.K = self.K + dt * self.save * Y
        for ln, Q, I, r, top, lo in (("lnH", "Qh", Ih, self.rh, np.log(p["hardware_performance_ceiling"]), self.lnH0),
                                     ("lnS", "Qs", Is, self.rs, np.log(p["software_ceiling"]), 0.0)):
            new = getattr(self, Q) + I * dt
            damp = np.maximum(top - getattr(self, ln), 0) / (top - lo)
            setattr(self, ln, np.minimum(getattr(self, ln) + r * damp * np.log(new / getattr(self, Q)), top))
            setattr(self, Q, new)
        self.histH.append(self.lnH.copy())
        for k in f:
            g = np.where(self.woke, self.g1[k], self.g0[k])
            if k == "train":
                g = np.where(dear, 0.0, g)
            f[k] = np.minimum(f[k] * np.exp(g * dt), np.maximum(self.top[k], f[k]))
        self.step += 1
        return rec


def simulate(P, shape, end=2100.0, trace=False, **kw):
    """Years at which each milestone is reached (nan when not by `end`)."""
    m = Model(P, shape, **kw)
    steps = int(round((end - YEAR0) / m.dt))
    out = {k: np.full(m.n, np.nan) for k in ("g20", "g100", "r20", "r100", "wake", "sub_agi", "agi")}
    top = m.T["goods"][:, -1]
    t20 = m.T["goods"][:, int(round(0.2 * m.N)) - 1]
    tr = []
    for s in range(steps + 1):
        year = YEAR0 + s * m.dt
        r = m.advance()
        for k, hit in (("g20", r["goods"] >= 0.2 - 1e-9), ("g100", r["goods"] >= 1 - 1e-9), ("r20", r["rnd"] >= 0.2 - 1e-9),
                       ("r100", r["rnd"] >= 1 - 1e-9), ("wake", m.woke), ("sub_agi", r["run"] >= t20), ("agi", r["run"] >= top)):
            new = hit & np.isnan(out[k])
            out[k][new] = year
        if trace:
            tr.append({k: v.copy() for k, v in r.items()})
        elif s % 20 == 0 and all((~np.isnan(out[k])).all() for k in out):
            break
    if trace:
        return out, tr
    return out


def automated_at_start(P, shape, reading="B", **kw):
    """Share of goods and R&D tasks that AI could do in 2022. A: training and runtime compute; B: training compute with the full trade-off."""
    m = Model(P, shape, **kw)
    if reading == "A":
        r = m.automate()
        return r[1] / m.N, r[2] / m.N
    reach = (m.run_size()[:, None] + m.maxtr) + 1e-9
    return (m.T["goods"] <= reach).mean(1), (m.T["rnd"] <= reach).mean(1)


def _part(a):
    P, shape, kw = a
    np.seterr(all="ignore")
    return simulate(P, shape, **kw)


def simulate_many(P, shape, procs=3, size=500, **kw):
    """The same as simulate, in parts of similar AGI requirement so that finished parts stop early."""
    from multiprocessing import get_context
    order = np.argsort(P["full_automation_requirements_training"], kind="stable")
    cuts = [order[i:i + size] for i in range(0, len(order), size)]
    with get_context("spawn").Pool(procs) as pool:
        res = pool.map(_part, [({k: v[c] for k, v in P.items()}, shape, kw) for c in cuts], chunksize=1)
    out = {k: np.empty(len(order)) for k in res[0]}
    for c, r in zip(cuts, res):
        for k in out:
            out[k][c] = r[k]
    return out
