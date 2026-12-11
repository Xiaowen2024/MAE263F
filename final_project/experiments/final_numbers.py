"""Write final_report/numbers.tex (every number and table row in the final report)
and copy the report's figures to final_report/figures/. Run after all experiments."""

import json
import re
import shutil

from common import FIGS, PROJECT, RESULTS, np

REPORT = PROJECT.parent / "final_report"
OUT = REPORT / "numbers.tex"
CONDS = [("dm_matched", "Matched"), ("dm_mismatch", "Mismatch"),
         ("dm_matched_fine", r"Matched, $\Delta t/4$"), ("dm_mismatch_fine", r"Mismatch, $\Delta t/4$")]
MAIN = "dm_mismatch"          # condition shown in the result figures
FIGURES = ["schematic", "verify_dismech", f"hybrid_{MAIN}", f"benchmark_{MAIN}", f"replay_{MAIN}"]
TOL = 5.0                     # mm, success threshold (plan.TOL)


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def mm(x):
    """Format a length in m as mm, with sensible precision."""
    v = 1e3 * x
    if v < 0.01:
        return sci(v)
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def load(name):
    return json.load(open(RESULTS / name))


N = {}

# ---- verification (as in the midterm report)
h = np.load(RESULTS / "verify_hw3.npz")
N["HWdiff"] = sci(float(h["err"].max()))
c = np.load(RESULTS / "verify_cantilever.npz")
N["CantLargeErr"] = f"{100 * abs(c['der'][-1] - c['el'][-1]) / c['el'][-1]:.2f}\\%"
a = load("verify_analytic.json")
N["AxialErr"] = sci(a["axial"]["rel_err"])
N["TwistErr"] = sci(a["twist_max_rel_err"])
g5 = [r for r in a["gradcheck"] if r["h_rel"] == 1e-5]
N["GradWorst"] = sci(max(r["rel_err"] for r in g5))
v = np.load(RESULTS / "verify_convergence.npz")
dts = list(np.round(v["dts"], 6))
N["ConvDtErr"] = f"{1e3 * float(v['err_dt'][dts.index(0.01)]):.1f}"
N["ConvNErr"] = f"{1e3 * float(v['e_move'][list(v['nvs']).index(21)]):.1f}"
t = load("timing.json")
N["RollTime"] = f"{t['rollout_s']:.2f}"
N["GradTime"] = f"{t['grad_s']:.2f}"

d = load("verify_dismech.json")
rest = max(d[k]["rest_max_dx"] for k in d)
N["DMrest"] = "$<10^{-14}$" if rest < 1e-14 else sci(rest)
N["DMsolverMatched"] = f"{1e6 * d['matched']['solver_rmse']:.2f}"
N["DMsolverMis"] = f"{1e6 * d['mismatch']['solver_rmse']:.2f}"
N["DMsolverMax"] = f"{1e6 * max(d[k]['solver_max'] for k in d):.1f}"
N["DMdtErr"] = f"{1e3 * d['matched']['dt_rmse']:.1f}--{1e3 * d['mismatch']['dt_rmse']:.1f}"
N["DMdtMatched"] = f"{1e3 * d['matched']['dt_rmse']:.1f}"
N["DMdtMis"] = f"{1e3 * d['mismatch']['dt_rmse']:.1f}"

# DisMech fallback: steps redone as two half steps, over all cached DisMech runs
n_split = n_steps = 0
for f in (RESULTS / "dismech").glob("*.npz"):
    if f.name.endswith("_in.npz") or f.name.startswith("settle_"):
        continue
    d_ = np.load(f)
    n_split += int(d_["n_split"]) if "n_split" in d_.files else 0
    fi = f.with_name(f.stem + "_in.npz")
    if fi.exists():
        di = np.load(fi, allow_pickle=True)
        n_steps += di["P"].shape[0] * di["P"].shape[1] * int(di["cfg"].item()["substeps"])
N["DMsplit"] = str(n_split)
N["DMsteps"] = f"{int(round(n_steps, -3)):,}".replace(",", "{,}")

# ---- model fits, one table row per condition
rows = []
for cond, label in CONDS:
    cal, hyb = load(f"calibrate_{cond}.json"), load(f"hybrid_{cond}.json")
    tr = np.array(cal["true"])
    rb = np.array(cal["fitted"]) / tr
    rh = np.array(hyb["fitted"]) / tr
    rows.append(f"{label} & Baseline & " + " & ".join(f"{x:.2f}" for x in rb)
                + f" & {mm(cal['train_rmse_fit'])} & {mm(cal['test_rmse_fit'])} \\\\")
    rows.append(" & Hybrid & " + " & ".join(f"{x:.2f}" for x in rh)
                + f" & {mm(hyb['train_rmse'])} & {mm(hyb['test_rmse'])} \\\\")
    if cond != CONDS[-1][0]:
        rows.append("\\midrule")
    key = re.sub(r"[^A-Za-z]", "", cond.replace("dm_", "").title())
    N[f"CalTest{key}"] = mm(cal["test_rmse_fit"])
    N[f"HybTest{key}"] = mm(hyb["test_rmse"])
    N[f"CalTrain{key}"] = mm(cal["train_rmse_fit"])
    N[f"HybTrain{key}"] = mm(hyb["train_rmse"])
    N[f"HybRatio{key}"] = f"{cal['test_rmse_fit'] / hyb['test_rmse']:.0f}"
    for nm, x in zip(("EI", "GJ", "C"), rb):
        N[f"Cal{nm}{key}"] = f"{x:.2f}"
    for nm, x in zip(("EI", "GJ", "C"), rh):
        N[f"Hyb{nm}{key}"] = f"{x:.2f}"
    N[f"HybTime{key}"] = f"{hyb['time'] / 60:.0f}"
    N[f"HybWorstProg{key}"] = mm(max(hyb["test_rmse_per_prog"]))
N["FitRows"] = "\n".join(rows)

# ---- benchmark, one table row per condition and planner
rows = []
for cond, label in CONDS:
    b = load(f"bench_{cond}.json")
    tasks = sorted({r["task"] for r in b})
    key = re.sub(r"[^A-Za-z]", "", cond.replace("dm_", "").title())
    for j, p in enumerate(("oracle", "baseline", "hybrid")):
        R = [r for r in b if r["planner"] == p]
        rep = 1e3 * np.array([r["replayed_rmse"] for r in R])
        pred = 1e3 * np.array([r["predicted_rmse"] for r in R])
        succ = np.mean(rep < TOL)
        tim = np.median([r["time"] for r in R])   # median: the first plan includes compilation
        first = f"\\multirow{{3}}{{*}}{{{label}}}" if j == 0 else ""
        rows.append(f"{first} & {p.capitalize()} & {rep.mean():.2f} & {np.median(rep):.2f} & "
                    f"{rep.max():.1f} & {100 * succ:.0f}\\% & {np.mean(np.abs(pred - rep)):.2f} & "
                    f"{tim:.0f} \\\\")
        P = p.capitalize()
        N[f"Rep{P}{key}"] = f"{rep.mean():.2f}"
        N[f"Max{P}{key}"] = f"{rep.max():.1f}"
        N[f"Succ{P}{key}"] = f"{100 * succ:.0f}\\%"
        N[f"Gap{P}{key}"] = f"{np.mean(np.abs(pred - rep)):.2f}"
        N[f"Time{P}{key}"] = f"{tim:.0f}"
    rb_ = np.array([r["replayed_rmse"] for r in b if r["planner"] == "baseline"])
    rh_ = np.array([r["replayed_rmse"] for r in b if r["planner"] == "hybrid"])
    ro_ = np.array([r["replayed_rmse"] for r in b if r["planner"] == "oracle"])
    gap = rb_.mean() - ro_.mean()
    N[f"Closed{key}"] = f"{100 * (rb_.mean() - rh_.mean()) / gap:.0f}\\%" if gap > 1e-4 else "--"
    N[f"HybWins{key}"] = f"{int(np.sum(rh_ < rb_))}"
    N[f"NTasks{key}"] = str(len(tasks))
    idle = 1e3 * np.array([r["idle_rmse"] for r in b if r["planner"] == "oracle"])
    N[f"Idle{key}"] = f"{idle.min():.0f}--{idle.max():.0f}"
    if cond != CONDS[-1][0]:
        rows.append("\\midrule")
N["BenchRows"] = "\n".join(rows)

# larger rolls (main condition)
fo = RESULTS / f"bench_{MAIN}_ood.json"
if fo.exists():
    b = json.load(open(fo))
    for p in ("oracle", "baseline", "hybrid"):
        rep = 1e3 * np.array([r["replayed_rmse"] for r in b if r["planner"] == p])
        P = p.capitalize()
        N[f"OodRep{P}"] = f"{rep.mean():.2f}"
        N[f"OodMax{P}"] = f"{rep.max():.0f}"
        N[f"OodSucc{P}"] = f"{100 * np.mean(rep < TOL):.0f}\\%"
    idle = 1e3 * np.array([r["idle_rmse"] for r in b if r["planner"] == "oracle"])
    worst = max(b, key=lambda r: r["replayed_rmse"] if r["planner"] == "baseline" else 0)
    N["OodWorstBase"] = f"{1e3 * worst['replayed_rmse']:.0f}"
    N["OodWorstBasePred"] = f"{1e3 * worst['predicted_rmse']:.0f}"
    N["OodWorstIdle"] = f"{1e3 * worst['idle_rmse']:.0f}"

# fine mismatch: the task on which even the oracle (our solver at dt) fails
bf = load(f"bench_{MAIN}_fine.json")
rep_o = {r["task"]: r["replayed_rmse"] for r in bf if r["planner"] == "oracle"}
hard = max(rep_o, key=rep_o.get)
for p in ("oracle", "baseline", "hybrid"):
    r = next(r for r in bf if r["planner"] == p and r["task"] == hard)
    N[f"FineHard{p.capitalize()}"] = f"{1e3 * r['replayed_rmse']:.1f}"
    N[f"FineHardPred{p.capitalize()}"] = f"{1e3 * r['predicted_rmse']:.1f}"

# strain ranges (main condition)
sr = load(f"strain_range_{MAIN}.json")
N["TrainKmax"] = f"{max(r['khat'][2] for r in sr['train']):.1f}"
N["TrainTmax"] = f"{max(r['tauhat'][2] for r in sr['train']):.1f}"
ood = {k: v for k, v in sr["tasks"].items() if int(k) >= 100}
N["OodTmax"] = f"{max(r['tauhat'][2] for r in ood.values()):.1f}"
N["OodKmax"] = f"{max(r['khat'][2] for r in ood.values()):.1f}"
N["TaskTmax"] = f"{max(r['tauhat'][2] for k, r in sr['tasks'].items() if int(k) < 100):.1f}"

# learned laws: where the hybrid's torque law turns over, and law errors in range
hy = load(f"hybrid_{MAIN}.json")
L = hy["laws"]
tau = np.array(L["hybrid"]["tau"])
T = np.array(L["hybrid"]["T"])
kk_ = np.array(L["reference"]["k"])
N["MomentExtrap"] = f"{100 * (1 - np.array(L['hybrid']['M'])[-1] / np.array(L['reference']['M'])[-1]):.0f}\\%"
N["MomentExtrapK"] = f"{kk_[-1]:.0f}"
# fine condition: the torsion law absorbs the time-discretization error
Lf = load(f"hybrid_{MAIN}_fine.json")["laws"]
tf = np.array(Lf["hybrid"]["tau"])
j = int(np.argmin(np.abs(tf - 10.0)))
N["FineTorqueRatio"] = f"{Lf['hybrid']['T'][j] / Lf['reference']['T'][j]:.1f}"
kk = np.array(L["reference"]["k"])
inr = kk <= float(N["TrainKmax"])
Mref, Mh, Mb = (np.array(L[m]["M"]) for m in ("reference", "hybrid", "baseline"))
N["LawErrHyb"] = f"{100 * np.max(np.abs(Mh[inr] - Mref[inr])) / np.max(Mref[inr]):.0f}\\%"
N["LawErrBase"] = f"{100 * np.max(np.abs(Mb[inr] - Mref[inr])) / np.max(Mref[inr]):.0f}\\%"
tt = np.array(L["reference"]["tau"])
intau = tt <= float(N["TrainTmax"])
Tref = np.array(L["reference"]["T"])
Tb = np.array(L["baseline"]["T"])
N["TLawErrHyb"] = f"{100 * np.max(np.abs(T[intau] - Tref[intau])) / np.max(Tref[intau]):.0f}\\%"
N["TLawErrBase"] = f"{100 * np.max(np.abs(Tb[intau] - Tref[intau])) / np.max(Tref[intau]):.0f}\\%"

# replay example
rp = RESULTS / f"logs/replay_{MAIN}.log"
if rp.exists():
    m = re.search(r"task (\d+): baseline ([\d.]+) mm, hybrid ([\d.]+) mm", rp.read_text())
    N["ReplayTask"], N["ReplayBase"], N["ReplayHyb"] = m.group(1), m.group(2), m.group(3)

with open(OUT, "w") as f:
    f.write("% generated by final_project/experiments/final_numbers.py -- do not edit\n")
    for k, x in N.items():
        f.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
for name in FIGURES:
    shutil.copy(FIGS / f"{name}.pdf", REPORT / "figures" / f"{name}.pdf")
for k, x in N.items():
    if "Rows" not in k:
        print(f"{k:20s} {x}")
