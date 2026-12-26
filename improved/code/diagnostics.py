"""python3 code/diagnostics.py <inputs folder> [<out folder>]
Two diagnostics of the second check, written AFTER the main number was seen. They change nothing in the main result.
1. The trade-off between training and runtime compute, alone, in the two best-guess scenarios of the table in Part 2, p. 49-50.
2. The quantiles of the sampled inputs that the results page prints, beside our draws, and beside draws on the log-odds scale for the
   parameters that the parameter sheet marks as a fraction ("frac") or the inverse of one ("inv_frac")."""
import os
import re
import sys

import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import load  # noqa: E402
import model  # noqa: E402
import sample  # noqa: E402

SHOW = ("flop_gap_training", "flop_gap_runtime", "runtime_training_max_tradeoff", "rnd_parallelization_penalty", "goods_vs_rnd_requirements_training")
QUANTILES = ("0.1", "0.2", "0.5", "0.8", "0.9")


def log_odds(u, cons, best, aggr, inverse, edge=1e-8):
    """As sample.value, with straight lines in the log-odds of the fraction. A limit of exactly 1 is moved by `edge`."""
    def lo(v):
        f = min(1 / v if inverse else v, 1 - edge)
        return np.log(f / (1 - f))
    a, b, c = lo(cons), lo(best), lo(aggr)
    f = 1 / (1 + np.exp(-np.where(u < 0.5, a + 2 * u * (b - a), b + (2 * u - 1) * (c - b))))
    return 1 / f if inverse else f


class LogOdds(sample.Sampler):
    kinds = {}

    def params(self, u, fixed):
        P = super().params(u, fixed)
        for k, kind in self.kinds.items():
            if k in self.free and k not in fixed and kind in ("frac", "inv_frac"):
                P[k] = log_odds(u[:, self.free.index(k)], *self.V[k], inverse=kind == "inv_frac")
        return P


def main():
    folder = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "out")
    os.makedirs(out, exist_ok=True)
    np.seterr(all="ignore")
    t, shape, lines = load.page(folder), load.curve_shape(folder), []

    def say(x=""):
        lines.append(x)
        print(x, flush=True)

    say("DIAGNOSTICS written after the main number was seen. They change nothing in out/checks.txt.")
    say()
    say("1. TRADE-OFF ALONE, best-guess scenarios: our year of 100 percent (compare with Part 2, p. 49-50)")
    sc = load.scenarios(t)
    for name in [k for k in sc if k[1] == "Best guess"][:2][::-1]:
        for n in (0.5, 2.0, 6.0, -1.0):
            years = []
            for cap in (1e30, 10 ** 1.5):
                P = {k: np.array([v]) for k, v in sc[name].items()}
                P["full_automation_requirements_runtime"] = load.per_year(P["full_automation_requirements_runtime"])
                P["runtime_training_tradeoff"][:], P["runtime_training_max_tradeoff"][:] = n, cap
                years.append(model.simulate(P, shape)["g100"][0])
            say("   requirement %.0e, %s: no cap %.1f, cap of 1.5 orders of magnitude %.1f" % (sc[name]["full_automation_requirements_training"], "N = %.1f" % n if n > 0 else "no trade-off", *years))

    ws = openpyxl.load_workbook(load.path(folder, "sheet"), data_only=True, read_only=True)["Parameters"]
    rows = list(ws.iter_rows(values_only=True))
    LogOdds.kinds = {r[0]: r[rows[0].index("Type")] for r in rows[1:] if r[0]}
    ids = load.names(t)
    printed = [r for _, r in load.tables(t) if r and "mean" in r[0] and any("Effective FLOP gap (training)" in x[0] for x in r[1:])]
    for which, title in ((0, "first Monte Carlo"), (1, "second Monte Carlo")):
        head = printed[which][0]
        target = {ids[re.sub(r"\s+", " ", r[0])]: r for r in printed[which][1:] if re.sub(r"\s+", " ", r[0]) in ids}
        names, R = load.rank_correlations(t, which)
        say()
        say("2. SAMPLED INPUTS, %s, 10,000 draws after drawing again; quantiles %s" % (title, ", ".join(QUANTILES)))
        med = {}
        for label, cls in (("log-uniform (used)", sample.Sampler), ("log-odds", LogOdds)):
            S = cls(load.ranges(t, which), names, R, load.cdf(folder, which == 1))
            P, _ = sample.accepted_draws(S, 10_000, 320, shape, load.per_year, reading="B")
            o = model.simulate_many(P, shape)
            T = o["g100"] - o["g20"]
            med[label] = (np.median(T[~np.isnan(T)]), {k: np.quantile(P[k], [float(q) for q in QUANTILES]) for k in SHOW})
        for k in SHOW:
            say("   %s (%s)" % (k, LogOdds.kinds.get(k)))
            say("      %-20s %s" % ("results page", "  ".join("%.4g" % float(target[k][head.index(q)]) for q in QUANTILES)))
            for label in med:
                say("      %-20s %s" % (label, "  ".join("%.4g" % v for v in med[label][1][k])))
        for label in med:
            say("   median years from 20 to 100 percent, %s: %.3f" % (label, med[label][0]))
    open(os.path.join(out, "diagnostics.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
