"""python3 code/run_all.py <inputs folder> [<out folder>]
The takeoff model written from the report, its nine scenarios, and the Monte Carlo behind the main number. All rules: log/frozen.txt.
About six minutes on three cores."""
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import load  # noqa: E402
import model  # noqa: E402
import sample  # noqa: E402

SEEDS, N_RUN = (320, 321, 322, 323, 324), 10_000
GOODS, YEAR = "20-100% economic automation", "100% automation year"


def draw(ctx, which, seed, n=N_RUN, raw=False, reading="B", **kw):
    t, shape, folder = ctx
    names, R = load.rank_correlations(t, which)
    S = sample.Sampler(load.ranges(t, which), names, R, load.cdf(folder, which == 1), raw_signs=raw)
    return sample.accepted_draws(S, n, seed, shape, load.per_year, reading=reading, **kw)


def takeoff(o):
    T = o["g100"] - o["g20"]
    return T[~np.isnan(T)]


def main():
    folder = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "out")
    os.makedirs(out, exist_ok=True)
    np.seterr(all="ignore")
    t = load.page(folder)
    shape = load.curve_shape(folder)
    ctx = (t, shape, folder)
    tables, scen = load.quantile_tables(t)
    lines = []

    def say(x=""):
        lines.append(x)
        print(x, flush=True)

    def printed(table, q, col):
        head = tables[table][0]
        row = next(r for r in tables[table] if r[0] == q)
        return row[head.index(col)]

    # 1. the nine scenarios of the reports page
    sc = load.scenarios(t)
    P = {k: np.array([d[k] for d in sc.values()], float) for k in next(iter(sc.values()))}
    P["full_automation_requirements_runtime"] = load.per_year(P["full_automation_requirements_runtime"])
    o = model.simulate(P, shape, end=2130)
    say("NINE SCENARIOS: years from 20 to 100 percent of tasks, and year of 100 percent (within 4 percent or one step of 0.1)")
    good = 0
    with open(os.path.join(out, "scenarios.tsv"), "w") as f:
        f.write("timelines\tcase\tduration\tduration_printed\tyear_100\tyear_100_printed\n")
        for i, k in enumerate(sc):
            h = dict(zip(scen[0], scen[i + 1]))
            a, b = o["g100"][i] - o["g20"][i], float(h[GOODS])
            ok = abs(a - b) <= max(0.04 * b, 0.1) + 1e-6
            good += ok
            f.write("%s\t%s\t%.1f\t%s\t%.1f\t%s\n" % (*k, a, h[GOODS], o["g100"][i], h[YEAR]))
            say("%s %-20s %-13s ours %5.1f, report %5s;   %.1f, report %s" % ("passed" if ok else "FAILED", *k, a, h[GOODS], o["g100"][i], h[YEAR]))
    say("%d of 9 pass" % good)

    # 2. the main number
    target = float(printed(0, "0.50", GOODS))
    runs = {}
    for reading in "BA":
        res = []
        for s in SEEDS:
            P, info = draw(ctx, 0, s, reading=reading)
            o = model.simulate_many(P, shape)
            res.append((takeoff(o), o, info, P))
        runs[reading] = res
    pooled = np.concatenate([r[0] for r in runs["B"]])
    g = np.random.default_rng(0)
    boot = np.std([np.median(pooled[g.integers(0, len(pooled), len(pooled))]) for _ in range(400)])
    med = float(np.median(pooled))
    say()
    say("MAIN NUMBER: median years from 20 to 100 percent of cognitive tasks, when 100 percent comes before 2100")
    say("%s ours %.3f, report %s (must round to it)" % ("passed" if round(med, 1) == target else "FAILED", med, target))
    say("       medians of the five batches of 10,000: %s; simulation error of the pooled median %.3f" % (", ".join("%.2f" % np.median(r[0]) for r in runs["B"]), boot))
    say("       simulation error of a median of one batch: %.3f" % (boot * np.sqrt(5)))
    a = np.concatenate([r[0] for r in runs["A"]])
    say("       with the first reading of the rule for drawing again (reading A of log/frozen.txt): %.3f" % np.median(a))
    gap = np.median(np.log10(np.concatenate([r[3]["flop_gap_training"] for r in runs["B"]])))
    say("       median gap in training requirements after drawing again: %.2f orders of magnitude (summary page 3.3; Part 2, p. 53, about 3.5); draws left out: %d of 50,000"
        % (gap, sum(r[2]["left out"] for r in runs["B"])))
    allyear = np.concatenate([np.where(np.isnan(r[1]["g100"]), 9999, r[1]["g100"]) for r in runs["B"]])
    rnd = np.concatenate([(r[1]["r100"] - r[1]["r20"])[~np.isnan(r[1]["r100"] - r[1]["r20"])] for r in runs["B"]])
    with open(os.path.join(out, "quantiles.tsv"), "w") as f:
        f.write("quantile\tyears_goods\treport\tyears_rnd\treport\tyear_100\treport\n")
        for q in ("0.01", "0.10", "0.20", "0.50", "0.80", "0.90", "0.99"):
            y = np.quantile(allyear, float(q))
            row = (q, "%.1f" % np.quantile(pooled, float(q)), printed(0, q, GOODS), "%.1f" % np.quantile(rnd, float(q)), printed(0, q, "20-100% R&D automation"),
                   "%.1f" % y if y < 2100 else ">= 2100", printed(0, q, YEAR).replace("\u2265", ">="))
            f.write("\t".join(row) + "\n")
            say("       quantile %s: years in goods %s (report %s), in R&D %s (%s), year of 100 percent %s (%s)" % row)

    # 3. the second Monte Carlo, with the aggressive distribution of requirements
    P, info = draw(ctx, 1, SEEDS[0])
    m2 = float(np.median(takeoff(model.simulate_many(P, shape))))
    t2 = float(printed(1, "0.50", GOODS))
    say()
    say("%s second Monte Carlo (aggressive distribution of requirements), one batch: ours %.3f, report %s" % ("passed" if round(m2, 1) == t2 else "FAILED", m2, t2))

    # 4. wrong versions, one batch each
    say()
    say("WRONG VERSIONS: must fall outside %.2f to %.2f, and must move our own median" % (target - .05, target + .05))
    base = float(np.median(runs["B"][0][0]))

    def one(name, P, **kw):
        x = float(np.median(takeoff(model.simulate_many(P, shape, **kw))))
        say("%s %-55s %.3f (ours %.3f)" % ("passed" if not target - .05 <= x < target + .05 and abs(x - base) > 2 * boot * np.sqrt(5) else "FAILED", name, x, base))

    one("gap in requirements at its best guess, no drawing again", draw(ctx, 0, SEEDS[0], fixed=("flop_gap_training",), resample=False)[0])
    one("rank correlations read in raw values", draw(ctx, 0, SEEDS[0], raw=True)[0])
    P = {k: v.copy() for k, v in runs["B"][0][3].items()}
    P["runtime_training_tradeoff"] = np.full_like(P["runtime_training_tradeoff"], -1.0)
    one("no trade-off between training and runtime", P)
    one("AI does no work in the model", runs["B"][0][3], ai_works=False)

    # 5. sensitivities, one batch each, never swapped in
    say()
    say("OTHER CHOICES, first batch (ours %.3f)" % base)
    P = runs["B"][0][3]
    for name, kw in (("step of 0.05 years", dict(dt=0.05)), ("40 tasks", dict(N=40)), ("200 tasks", dict(N=200)), ("penalty for parallel work on each input", dict(penalty_inside=True)),
                     ("experiments run on the compute of software R&D", dict(experiments="software")), ("no productivity growth in R&D", dict(tfp_rnd=False))):
        say("       %-50s %.3f" % (name, np.median(takeoff(model.simulate_many(P, shape, **kw)))))
    shutil.copy(os.path.join(HERE, "choices.tsv"), os.path.join(out, "choices.tsv"))
    open(os.path.join(out, "checks.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    a = time.time()
    main()
    print("minutes: %.1f" % ((time.time() - a) / 60))
