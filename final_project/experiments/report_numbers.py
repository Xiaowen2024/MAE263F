"""Write midterm_report/numbers.tex: every number quoted in the report, from results/."""

import json
import re

from common import PROJECT, RESULTS, np

OUT = PROJECT.parent / "midterm_report" / "numbers.tex"


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def pct(x, d=2):
    return f"{100 * x:.{d}f}\\%"


def order_range(o):
    o = np.asarray(o)
    return f"{o.min():.2f}--{o.max():.2f}"


N = {}

# V1 homework 3
h = np.load(RESULTS / "verify_hw3.npz")
N["HWdiff"] = sci(float(h["err"].max()))
N["HWexc"] = f"{1e3 * np.ptp(h['ref'][:, 2]):.0f}"
if "iters" in h:
    N["HWiters"] = f"{h['iters'].mean():.2f}"
else:   # older result files: read the count from the run log
    log = (RESULTS / "logs" / "verify_hw3.log").read_text()
    N["HWiters"] = re.search(r"Newton iters/step ([\d.]+)", log).group(1)

# V2 cantilever
c = np.load(RESULTS / "verify_cantilever.npz")
lams, el, der = c["lams"], c["el"], c["der"]
N["CantSmallErr"] = pct(abs(der[0] - lams[0] / 8) / (lams[0] / 8))
N["CantLargeErr"] = pct(abs(der[-1] - el[-1]) / el[-1])
N["CantErrFortyOne"] = pct(float(c["errs"][list(c["nvs"]).index(41)]))
nv = c["nvs"]
N["CantOrder"] = order_range(np.log(c["errs"][:-1] / c["errs"][1:]) / np.log((nv[1:] - 2) / (nv[:-1] - 2)))

# V3/V4 analytic + gradients
a = json.load(open(RESULTS / "verify_analytic.json"))
N["AxialErr"] = sci(a["axial"]["rel_err"])
N["TwistErr"] = sci(a["twist_max_rel_err"])
N["TwistDev"] = sci(a["twist_max_theta_dev"])
g5 = [r for r in a["gradcheck"] if r["h_rel"] == 1e-5]
N["GradParams"] = "$\\le " + sci(max(r["rel_err"] for r in g5 if "ctrl" not in r["param"]))[1:]
N["GradCtrl"] = "$\\le " + sci(max(r["rel_err"] for r in g5 if "ctrl" in r["param"]))[1:]
N["GradWorst"] = sci(max(r["rel_err"] for r in g5))

# V5 convergence
v = np.load(RESULTS / "verify_convergence.npz")
dts, e = v["dts"], v["err_dt"]
N["ConvDtOrder"] = order_range(np.log(e[:-1] / e[1:]) / np.log(dts[:-1] / dts[1:]))
N["ConvDtErr"] = f"{1e3 * float(e[list(np.round(dts, 6)).index(0.01)]):.1f}"
ne = v["nvs"][:-1] - 1
er = np.concatenate([v["e_rest"], v["e_move"]])
orders = list(np.log(v["e_rest"][:-1] / v["e_rest"][1:]) / np.log(ne[1:] / ne[:-1])) + \
         list(np.log(v["e_move"][:-1] / v["e_move"][1:]) / np.log(ne[1:] / ne[:-1]))
N["ConvNOrder"] = order_range(orders)
i21 = list(v["nvs"]).index(21)
N["ConvNErr"] = f"{1e3 * float(v['e_move'][i21]):.1f}"

# R1 calibration
for key, cond in [("Matched", "matched"), ("Mis", "mismatch")]:
    r = json.load(open(RESULTS / f"calibrate_{cond}.json"))
    ratio = np.array(r["fitted"]) / np.array(r["true"])
    for k, x in zip(["EI", "GJ", "C"], ratio):
        N[f"Cal{key}{k}"] = f"{x:.3f}"
    N[f"Cal{key}TrainI"] = f"{1e3 * r['train_rmse_init']:.1f}"
    N[f"Cal{key}TestI"] = f"{1e3 * r['test_rmse_init']:.1f}"
    mm = lambda x: sci(1e3 * x) if 1e3 * x < 0.01 else f"{1e3 * x:.2f}"
    N[f"Cal{key}Train"] = mm(r["train_rmse_fit"])
    N[f"Cal{key}Test"] = mm(r["test_rmse_fit"])
    if cond == "matched":
        N["CalMatchedWorst"] = sci(float(np.max(np.abs(ratio - 1))))
        for k, x in zip(["EI", "GJ", "C"], ratio):
            N[f"CalMatched{k}"] = f"{x:.6f}"

r = json.load(open(RESULTS / "calibrate_mismatch.json"))
T = np.array(r["test_rmse_t_fit"])
per = 1e3 * np.sqrt((T**2).mean(1))
worst = int(np.argmax(per))
good = np.delete(per, worst)
N["CalMisGood"] = f"{good.min():.0f}--{good.max():.0f}"
N["CalMisBadMax"] = f"{1e3 * T[worst].max():.0f}"
N["CalMisRatio"] = f"{r['test_rmse_fit'] / r['train_rmse_fit']:.1f}"
d = np.load(RESULTS / "reference_mismatch.npz")
N["CalMisBadRot"] = f"{np.abs(d['Rv'][len(d['Rv']) - len(per) + worst]).max():.2f}"
N["CalMatchedNit"] = str(json.load(open(RESULTS / "calibrate_matched.json"))["n_iter"])
N["CalMisEIx"] = f"{r['fitted'][0] / r['true'][0]:.2f}"
N["CalMisGJx"] = f"{r['fitted'][1] / r['true'][1]:.2f}"

# R2 planning
p = json.load(open(RESULTS / "plan_mismatch.json"))
rep = {k: np.array([r["replayed_rmse"] for r in p if r["planner"] == k]) for k in ("oracle", "baseline")}
pred = {k: np.array([r["predicted_rmse"] for r in p if r["planner"] == k]) for k in ("oracle", "baseline")}
idle = np.array([r["idle_rmse"] for r in p if r["planner"] == "oracle"])
N["PlanGapRatio"] = f"{rep['baseline'].mean() / rep['oracle'].mean():.1f}"
N["PlanOracleRep"] = f"{1e3 * rep['oracle'].mean():.1f}"
N["PlanBaseRep"] = f"{1e3 * rep['baseline'].mean():.1f}"
N["PlanBasePred"] = f"{1e3 * pred['baseline'].mean():.1f}"
N["PlanIdle"] = f"{1e3 * idle.min():.0f}--{1e3 * idle.max():.0f}"
w = int(np.argmax(rep["baseline"]))
N["PlanWorstTask"] = str(w + 1)
N["PlanWorstPred"] = f"{1e3 * pred['baseline'][w]:.1f}"
N["PlanWorstRep"] = f"{1e3 * rep['baseline'][w]:.1f}"
N["PlanWorstOracle"] = f"{1e3 * rep['oracle'][w]:.1f}"

# timing
t = json.load(open(RESULTS / "timing.json"))
N["RollTime"] = f"{t['rollout_s']:.2f}"
N["GradTime"] = f"{t['grad_s']:.2f}"
N["RollMaxIter"] = str(t["max_newton_iter"])

with open(OUT, "w") as f:
    f.write("% generated by final_project/experiments/report_numbers.py -- do not edit\n")
    for k, x in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
for k, x in N.items():
    print(f"{k:18s} {x}")
