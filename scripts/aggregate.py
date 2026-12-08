"""results/*.json -> tables (mean ± SD over seeds) + plots 1-6 (SPEC §6 Phase 7, §7.4, §8, §9).

  python scripts/aggregate.py                                   # full runs -> results/tables/main.md
  python scripts/aggregate.py --plots results/plots             # + plots
  python scripts/aggregate.py --smoke _smoke20000 --out results/tables/dev.md --plots results/plots/dev

Count metrics are recomputed from the stored confusion counts. Reduced (smoke) runs are skipped unless --smoke
selects them. Paired comparisons use seeds present in both arms: mean paired difference ± SD, Cohen's d_z and a
two-sided Wilcoxon signed-rank p (n = 5 gives little power: the smallest possible p is 0.0625; read the effect sizes).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ueft.metrics import from_counts  # noqa: E402

PAPER = {"nsl": {"acc": 88.90, "f1": 90.81, "fpr": 20.7}, "unsw": {"acc": 89.19, "f1": 90.14, "fpr": 11.3}}
TARGET_FPR = {"nsl": 15.0, "unsw": 9.0}                                  # §9
COLS = [("acc", "acc"), ("prec", "prec"), ("rec", "rec"), ("f1", "F1"), ("fpr", "FPR"), ("tnr", "TNR"),
        ("fpr_at_95tpr", "FPR@95TPR"), ("auroc", "AUROC"), ("ece", "ECE")]
REL_MIN_N = 50                                                          # plot 4: pooled samples per bin
FAMILIES = ["DoS", "Probe", "R2L", "U2R"]
PAIRS = [("A1", "A0"), ("A2", "A0"), ("A3", "A0"), ("A4", "A3"), ("A5", "A0"), ("A5", "A4"), ("A6", "A5")]
# categorical slots of the reference palette (dataviz skill), light mode; fixed order per entity
COLOR = {"A0": "#257de0", "A3": "#f47230", "A5": "#00b894", "A4": "#6a4ce2", "A2": "#6a4ce2"}
MARK = {"A0": "o", "A2": "^", "A3": "s", "A4": "D", "A5": "v"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


# ---------------------------------------------------------------- loading
def load(results: str, smoke: str, filt: str = "", protocol: str = "primary") -> dict:
    """protocol 'primary': each run's own test evaluation (run 5: test file scaled with the TRAIN scaler).
    protocol 'per_split': the paper's test scaling (a MinMaxScaler fit on the test file itself, SPEC §2 G7):
    final.per_split_test where present (same final model), else the run's own final if it was scored that way."""
    groups = defaultdict(list)
    for p in sorted(Path(results).glob("*.json")):
        if (smoke and not p.stem.endswith(smoke)) or (not smoke and "_smoke" in p.name) or filt not in p.name:
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(r, dict) or "config" not in r or "final" not in r:
            continue                                                    # not a run file (e.g. unsw_epochs.json)
        c, f = r["config"], r["final"]
        if protocol == "deploy":            # run 6 protocol C: prequential online adaptation on the paper's test file
            if "deploy" not in f:
                continue
            f = {**{k: v for k, v in f.items() if k not in ("per_family_recall", "mode_fpr", "mode_n", "deploy")},
                 **{k: v for k, v in f["deploy"].items() if k not in ("first_half", "second_half")},
                 "deploy_halves": {h: f["deploy"][h] for h in ("first_half", "second_half")}}
        elif protocol == "per_split":
            if "per_split_test" in f:
                f = {**{k: v for k, v in f.items() if k not in ("per_family_recall", "mode_fpr", "mode_n")},
                     **f["per_split_test"]}
            elif c.get("scaler", "per_split") != "per_split":
                continue
        if "tp" not in f:
            continue                                                    # stream-only run
        f = {**f, **from_counts(f["tp"], f["fp"], f["tn"], f["fn"])}
        groups[(c["arm"], c["dataset"], c.get("tag", ""), c.get("shift", "none"))].append(
            {"seed": c["seed"], "final": f, "rounds": r["rounds"], "config": c, "raw_final": r["final"]})
    return groups


def ms(v, scale=100.0, nd=2) -> str:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float) * scale
    if not len(v):
        return "–"
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}"


def rseries(run, key):
    return np.array([r.get(key) if r.get(key) is not None else np.nan for r in run["rounds"]], float)


def slope(y) -> float:
    y = np.asarray(y, float)
    m = np.isfinite(y)
    return float(np.polyfit(np.arange(len(y))[m], y[m], 1)[0]) if m.sum() >= 2 else np.nan


def accept_frac(run) -> np.ndarray:
    return np.array([(r.get("tier_frac") or {}).get("accept", np.nan) for r in run["rounds"]], float)


def sec_ratio(run) -> float:
    s = rseries(run, "sec")
    return float(s[-1] / s[0]) if len(s) > 1 and s[0] > 0 else np.nan


def table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


# ---------------------------------------------------------------- tables
def main_tables(G) -> list[str]:
    static = {k: v for k, v in G.items() if k[2] == "" and k[3] == "none"}
    out = ["## 1. Test set, end of stream (static streams)", "",
           "All values in %, mean ± SD over seeds; ECE ×100; seconds = total wall-clock per run.", ""]
    rows = []
    for (arm, ds, _, _), runs in sorted(static.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.append([arm, ds, str(len(runs))] + [ms([r["final"].get(c) for r in runs]) for c, _ in COLS]
                    + [ms([r["final"].get("sec_total") for r in runs], 1.0, 0)])
    out += table(["arm", "dataset", "n"] + [h for _, h in COLS] + ["seconds"], rows)

    rows = [[arm, str(len(runs))] + [ms([(r["final"].get("per_family_recall") or {}).get(f) for r in runs]) for f in FAMILIES]
            for (arm, ds, _, _), runs in sorted(static.items()) if ds == "nsl"]
    if rows:                                 # NSL only (run 3 is UNSW-only)
        out += ["", "## 2. Per-family recall (NSL test set, %)", ""]
        out += table(["arm", "n"] + FAMILIES, rows)
        out += ["", "Seen vs unseen (zero-day) recall cannot be split: the provided files carry only `labels5` (no "
                "attack names). §5 reports a proxy from the S2 attack-family holdout stream."]

    out += ["", "## 3. Stream: pseudo-label quality, triage, cost", "",
            "PL prec = precision of all stream predictions vs stream ground truth (A0/A1: before flipping). "
            "Accept prec = precision of the Accept tier (the labels that reach the optimiser). "
            "Slope = least-squares change per round (×100). sec ratio = last-round / first-round seconds.", ""]
    rows = []
    for (arm, ds, _, _), runs in sorted(static.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pl = [rseries(r, "pl_precision") for r in runs]
        ap = [rseries(r, "accept_precision") for r in runs]
        gated = any(np.isfinite(accept_frac(r)).any() for r in runs)
        rows.append([arm, ds, str(len(runs)),
                     ms([p[0] for p in pl]), ms([p[-1] for p in pl]), ms([slope(p) for p in pl]),
                     ms([np.nanmean(a) for a in ap]) if gated else "–",
                     ms([np.nanmin(a) for a in ap]) if gated else "–",
                     ms([slope(a) for a in ap]) if gated else "–",
                     ms([np.nanmean(accept_frac(r)) for r in runs]) if gated else "–",
                     ms([sec_ratio(r) for r in runs], 1.0)])
    out += table(["arm", "dataset", "n", "PL prec r1", "PL prec last", "PL slope", "Accept prec mean",
                  "Accept prec min", "Accept slope", "accept rate", "sec ratio"], rows)
    return out


def paired(G, a, b, ds, metric, key=("", "none")):
    ra = {r["seed"]: r["final"][metric] for r in G.get((a, ds) + key, [])}
    rb = {r["seed"]: r["final"][metric] for r in G.get((b, ds) + key, [])}
    seeds = sorted(set(ra) & set(rb))
    return np.array([100 * (ra[s] - rb[s]) for s in seeds], float)


def wilcoxon_p(d) -> float:
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan
    from scipy.stats import wilcoxon
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return np.nan


def paired_tables(G) -> list[str]:
    out = ["", "## 4. Paired comparisons over seeds (§7.4)", "",
           "Δ = first arm − second arm, in pp (mean ± SD); d_z = mean Δ / SD Δ; p = two-sided Wilcoxon signed-rank.", ""]
    rows = []
    for ds in ("nsl", "unsw"):
        for a, b in PAIRS:
            for m in ("f1", "fpr", "ece"):
                d = paired(G, a, b, ds, m)
                if not len(d):
                    continue
                sd = d.std(ddof=1) if len(d) > 1 else np.nan
                dz = d.mean() / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
                rows.append([f"{a} vs {b}", ds, m, str(len(d)), f"{d.mean():+.2f} ± {0 if np.isnan(sd) else sd:.2f}",
                             f"{dz:+.2f}" if np.isfinite(dz) else "–", f"{wilcoxon_p(d):.3f}" if np.isfinite(wilcoxon_p(d)) else "–"])
    return out + table(["comparison", "dataset", "metric", "n", "Δ (pp)", "d_z", "p"], rows)


def criteria_table(G) -> list[str]:
    out = ["", "## 5. Success criteria (§9)", "",
           "Hypotheses, not promises. A row that fails is reported as a negative result (§9).", ""]
    rows = []

    def mean(arm, ds, m):
        v = [r["final"].get(m) for r in G.get((arm, ds, "", "none"), [])]
        v = [x for x in v if x is not None]
        return 100 * float(np.mean(v)) if v else np.nan

    for ds in ("nsl", "unsw"):
        for arm in ("A3", "A5"):
            if (arm, ds, "", "none") not in G:
                continue
            fpr, f1 = mean(arm, ds, "fpr"), mean(arm, ds, "f1")
            rows.append([f"{ds} test FPR ≤ {TARGET_FPR[ds]:.0f} %", arm, f"{fpr:.2f}", "PASS" if fpr <= TARGET_FPR[ds] else "FAIL"])
            rows.append([f"{ds} F1 ≥ paper − 0.5 ({PAPER[ds]['f1'] - 0.5:.2f})", arm, f"{f1:.2f}",
                         "PASS" if f1 >= PAPER[ds]["f1"] - 0.5 else "FAIL"])
            d = paired(G, arm, "A0", ds, "f1")
            if len(d):
                rows.append([f"{ds} F1 drop vs A0 ≤ 1.0", arm, f"{d.mean():+.2f}", "PASS" if d.mean() >= -1.0 else "FAIL"])
            sl = [slope(rseries(r, "accept_precision")) for r in G[(arm, ds, "", "none")]]
            sl = float(np.nanmean(sl)) if sl else np.nan
            rows.append([f"{ds} Accept-precision trend non-decreasing (slope ×100/round)", arm, f"{100 * sl:+.3f}",
                         "PASS" if sl >= 0 else "FAIL"])
            e3, e0 = mean(arm, ds, "ece"), mean("A0", ds, "ece")
            if np.isfinite(e0):
                rows.append([f"{ds} ECE < A0 ({e0:.2f})", arm, f"{e3:.2f}", "PASS" if e3 < e0 else "FAIL"])
        # Zero-day recall (§9). The files have no attack-name column, so true "unseen" attacks cannot be isolated;
        # PROXY: R2L test recall on S2 (R2L absent from X0 and the first half of the stream), paired with A0.
        a0z = {r["seed"]: (r["final"].get("per_family_recall") or {}).get("R2L")
               for r in G.get(("A0", ds, "", "family_holdout"), [])}
        for arm in ("A3", "A5"):
            runs = G.get((arm, ds, "", "family_holdout"), [])
            if not runs:
                continue
            z = {r["seed"]: (r["final"].get("per_family_recall") or {}).get("R2L") for r in runs}
            zm = 100 * float(np.mean([v for v in z.values() if v is not None]))
            rows.append([f"{ds} zero-day recall ≥ 90 % (PROXY: S2 held-out R2L)", arm, f"{zm:.2f}",
                         "PASS" if zm >= 90 else "FAIL"])
            d = [100 * (z[k] - a0z[k]) for k in z if k in a0z and z[k] is not None and a0z[k] is not None]
            if d:
                rows.append([f"{ds} zero-day recall drop vs A0 ≤ 2 pp (PROXY)", arm, f"{np.mean(d):+.2f}",
                             "PASS" if np.mean(d) >= -2 else "FAIL"])
        if ("A5", ds, "", "none") in G:
            rr = [sec_ratio(r) for r in G[("A5", ds, "", "none")]]
            rows.append([f"{ds} cost per round flat (last/first ≤ 1.2)", "A5", f"{np.nanmean(rr):.2f}",
                         "PASS" if np.nanmean(rr) <= 1.2 else "FAIL"])
    return out + table(["criterion", "arm", "value (mean)", "verdict"], rows)


def shift_tables(G) -> list[str]:
    out = ["", "## 6. Shift streams (§7.2)", "",
           "S1 benign_holdout: injected-mode FPR (stream, rounds after injection; test = held-out service normals). "
           "S2 family_holdout: R2L recall (stream, after injection; test). Tag `rb*` = analyst arm, **uses stream labels**.", ""]
    rows = []
    for (arm, ds, tag, shift), runs in sorted(G.items(), key=lambda kv: (kv[0][3], kv[0][1], kv[0][0], kv[0][2])):
        if shift == "none":
            continue
        post = []
        for r in runs:
            n, a = rseries(r, "tag_n"), rseries(r, "tag_pred_attack")
            m = np.nan_to_num(n) > 0
            post.append(float(np.nansum(a[m] * n[m]) / np.nansum(n[m])) if m.any() else np.nan)   # a = fraction
        if shift == "benign_holdout":
            ps = [ps_final(r) for r in runs]
            tf = [r["raw_final"] if r["config"].get("scaler", "per_split") == "train_fit" else None for r in runs]
            test_ps, test_tf = [f and f.get("mode_fpr") for f in ps], [f and f.get("mode_fpr") for f in tf]
        else:
            test_ps = [(r["final"].get("per_family_recall") or {}).get("R2L") for r in runs]
            test_tf = []
        what = "mode FPR" if shift == "benign_holdout" else "R2L recall"
        rows.append([arm, ds, shift, tag or "", str(len(runs)), what, ms(post), ms(test_ps), ms(test_tf),
                     ms([f and f.get("fpr") for f in (ps_final(r) for r in runs)])])
    return out + table(["arm", "dataset", "shift", "tag", "n", "measure", "stream after injection",
                        "test (paper scaling)", "test (train-fit scaling)", "test FPR (paper scaling)"], rows)


def ps_final(r) -> dict | None:
    """The run's test metrics under the paper's per-file test scaling (None if it was not scored that way)."""
    f = r["raw_final"]
    if "per_split_test" in f:
        return f["per_split_test"]
    return f if r["config"].get("scaler", "per_split") == "per_split" else None


def other_tables(G) -> list[str]:
    rows = []
    for (arm, ds, tag, shift), runs in sorted(G.items()):
        if tag == "" or shift != "none":
            continue
        rows.append([arm, ds, tag, str(len(runs))] + [ms([r["final"].get(c) for r in runs]) for c in ("acc", "f1", "fpr", "ece")])
    if not rows:
        return []
    return ["", "## 7. Other tagged runs (reproduction epochs, flip sweep, deviations)", "",
            "Tags `fpr0.01` / `fpr0.02`: A5 at a larger X0 false-positive budget (operating-point trade-off, run 5); "
            "the untagged A5 uses 0.005, chosen by the pre-registered stream rule.", ""] + \
        table(["arm", "dataset", "tag", "n", "acc", "F1", "FPR", "ECE"], rows)


# ---------------------------------------------------------------- plots
def _style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _band(ax, runs, key, arm, label, ls="-", fn=None, lw=2.0):
    ys = [fn(r) if fn else rseries(r, key) for r in runs]
    L = min(len(y) for y in ys)
    Y = np.vstack([y[:L] for y in ys]) * 100
    m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
    x = np.arange(1, L + 1)
    ax.plot(x, m, ls, color=COLOR[arm], lw=lw, label=label, marker=MARK[arm] if L <= 25 else None, ms=5,
            markeredgecolor="white")
    ax.fill_between(x, m - s, m + s, color=COLOR[arm], alpha=0.15, lw=0)


def make_plots(G, outdir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    dss = [ds for ds in ("nsl", "unsw") if any(k[1] == ds and k[2] == "" and k[3] == "none" for k in G)]

    def static(arm, ds):
        return G.get((arm, ds, "", "none"), [])

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(outdir / name, dpi=160)
        plt.close(fig)
        made.append(name)

    # 1. pseudo-label precision vs round (headline)
    if dss:
        fig, axs = plt.subplots(1, len(dss), figsize=(8 * len(dss), 4), squeeze=False)
        for ax, ds in zip(axs[0], dss):
            for arm in ("A0", "A3", "A5"):
                if static(arm, ds):
                    _band(ax, static(arm, ds), "pl_precision", arm, f"{arm} all predictions")
            for arm in ("A3", "A5"):
                if static(arm, ds):
                    _band(ax, static(arm, ds), "accept_precision", arm, f"{arm} Accept tier (trained on)", ls="--")
            _style(ax, f"Pseudo-label precision by round — {ds.upper()}", "round", "precision (%)")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        save(fig, "plot1_pl_precision.png")

    # 2. test FPR by arm
    if dss:
        fig, axs = plt.subplots(1, len(dss), figsize=(6 * len(dss), 4), squeeze=False)
        for ax, ds in zip(axs[0], dss):
            arms = [a for a in ("A0", "A1", "A2", "A3", "A4", "A5", "A6") if static(a, ds)]
            v = [np.array([r["final"]["fpr"] for r in static(a, ds)]) * 100 for a in arms]
            m = [x.mean() for x in v]
            sd = [x.std(ddof=1) if len(x) > 1 else 0 for x in v]
            both = all(r["config"].get("scaler") == "train_fit" and "per_split_test" in r["raw_final"]
                       for a in arms for r in static(a, ds))
            if both:   # run 5: the same final models under both test scalings, side by side
                vp = [np.array([r["raw_final"]["per_split_test"]["fpr"] for r in static(a, ds)]) * 100 for a in arms]
                mp, sdp = [x.mean() for x in vp], [x.std(ddof=1) if len(x) > 1 else 0 for x in vp]
                xs = np.arange(len(arms))
                ax.bar(xs - 0.2, mp, yerr=sdp, color="#9cc3f0", width=0.38, capsize=3,
                       error_kw={"ecolor": INK2, "lw": 1}, label="paper scaling (test file scaled on its own)")
                ax.bar(xs + 0.2, m, yerr=sd, color=COLOR["A0"], width=0.38, capsize=3,
                       error_kw={"ecolor": INK2, "lw": 1}, label="train-fit scaling")
                ax.set_xticks(xs, [f"{a}\n{u:.1f} | {w:.1f}" for a, u, w in zip(arms, mp, m)])
                ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                          ncol=2)
            else:
                ax.bar(range(len(arms)), m, yerr=sd, color=COLOR["A0"], width=0.6, capsize=4,
                       error_kw={"ecolor": INK2, "lw": 1})
                ax.set_xticks(range(len(arms)), [f"{a}\n{v:.1f}" for a, v in zip(arms, m)])
            yt = ax.get_yaxis_transform()
            ax.axhline(PAPER[ds]["fpr"], color=INK, ls="--", lw=1)
            ax.text(1.01, PAPER[ds]["fpr"], f"paper {PAPER[ds]['fpr']}", transform=yt, va="center", fontsize=8, color=INK2)
            ax.axhline(TARGET_FPR[ds], color=INK, ls=":", lw=1)
            ax.text(1.01, TARGET_FPR[ds], f"target {TARGET_FPR[ds]:.0f}", transform=yt, va="center", fontsize=8, color=INK2)
            _style(ax, f"Test FPR by arm (mean ± SD) — {ds.upper()}", None, "FPR (%)")
        save(fig, "plot2_fpr_by_arm.png")

    # 3. abstention vs FPR reduction (per seed, paired with A0)
    if dss:
        fig, axs = plt.subplots(1, len(dss), figsize=(6 * len(dss), 4), squeeze=False)
        for ax, ds in zip(axs[0], dss):
            a0 = {r["seed"]: r["final"]["fpr"] for r in static("A0", ds)}
            for arm in ("A2", "A3", "A5"):
                pts = [(1 - np.nanmean(accept_frac(r)), 100 * (a0[r["seed"]] - r["final"]["fpr"]))
                       for r in static(arm, ds) if r["seed"] in a0]
                if pts:
                    x, y = zip(*pts)
                    ax.scatter(np.array(x) * 100, y, s=50, marker=MARK[arm], color=COLOR[arm if arm != "A2" else "A4"],
                               edgecolor="white", lw=1.5, label=arm, zorder=3)
            ax.axhline(0, color=INK2, lw=1)
            _style(ax, f"Abstention vs FPR reduction (per seed) — {ds.upper()}",
                   "abstention: Quarantine + Review (% of stream)", "A0 FPR − arm FPR (pp)")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        save(fig, "plot3_abstention_vs_fpr.png")

    # 4. reliability diagram A0 vs A3 (test, pooled over seeds)
    rel = [ds for ds in dss if any("reliability" in r["final"] for a in ("A0", "A3") for r in static(a, ds))]
    if rel:
        fig, axs = plt.subplots(1, len(rel), figsize=(4.6 * len(rel), 4.4), squeeze=False)
        for ax, ds in zip(axs[0], rel):
            ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", label="perfect calibration")
            for arm in ("A0", "A3"):
                agg = defaultdict(lambda: [0, 0.0, 0.0])
                for r in static(arm, ds):
                    for b in r["final"].get("reliability", []):
                        a = agg[b["lo"]]
                        a[0] += b["n"]; a[1] += b["n"] * b["conf"]; a[2] += b["n"] * b["acc"]
                if agg:
                    k = [i for i in sorted(agg) if agg[i][0] >= REL_MIN_N]     # skip near-empty bins
                    ax.plot([100 * agg[i][1] / agg[i][0] for i in k], [100 * agg[i][2] / agg[i][0] for i in k],
                            "-", marker=MARK[arm], color=COLOR[arm], lw=2, ms=6, markeredgecolor="white",
                            label=f"{arm} ({'raw-difference score' if arm == 'A0' else 'calibrated p_cal'})")
            ax.set_xlim(0, 100); ax.set_ylim(0, 100)
            ax.grid(axis="x", color=GRID, lw=0.8)
            _style(ax, f"Reliability, test set — {ds.upper()} (bins with ≥ {REL_MIN_N} samples)",
                   "confidence (%)", "accuracy (%)")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        save(fig, "plot4_reliability.png")

    # 5. S1: injected-mode FPR by round, and the drift signals (stacked panels, one y-axis each)
    s1 = [ds for ds in ("nsl", "unsw") if any(k[1] == ds and k[3] == "benign_holdout" and k[2] == "" for k in G)]
    if s1:
        fig, axs = plt.subplots(2, len(s1), figsize=(6 * len(s1), 6.4), squeeze=False, sharex="col")
        for j, ds in enumerate(s1):
            ax = axs[0, j]
            inj = None
            for arm, lw in (("A0", 6.0), ("A3", 4.0), ("A4", 2.5), ("A5", 1.2)):
                runs = G.get((arm, ds, "", "benign_holdout"), [])
                if not runs:
                    continue
                def mode_fpr(r):
                    n, a = rseries(r, "tag_n"), rseries(r, "tag_pred_attack")
                    return np.where(np.nan_to_num(n) > 0, a, np.nan)          # tag_pred_attack is a fraction
                _band(ax, runs, None, arm, arm, fn=mode_fpr, lw=lw)
                n0 = rseries(runs[0], "tag_n")
                hit = np.flatnonzero(np.nan_to_num(n0) > 0)
                inj = hit[0] + 1 if len(hit) else inj
            if inj:
                ax.axvline(inj - 0.5, color=INK2, lw=1, ls=":")
                ax.text(inj - 0.4, 2, "injection", fontsize=8, color=INK2)
            ax.set_ylim(-2, 105)
            _style(ax, f"S1 injected benign mode: stream FPR — {ds.upper()}", None, "mode FPR (%)")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center left")
            ax = axs[1, j]
            runs = G.get(("A4", ds, "", "benign_holdout"), [])
            if runs:
                for key, lab, col, ls in (("D_t", "D_t (rolling EMA-ref PSI, feeds the gate)", COLOR["A3"], "-"),
                                          ("psi_frozen_all", "PSI vs frozen X0 reference (logged only)", COLOR["A0"], "--")):
                    k = key if any(key in r for r in runs[0]["rounds"]) else "psi_frozen"
                    Y = np.vstack([rseries(r, k) for r in runs])
                    x = np.arange(1, Y.shape[1] + 1)
                    ax.plot(x, np.nanmean(Y, 0), ls, color=col, lw=2, label=lab)
                    ax.fill_between(x, np.nanmin(Y, 0), np.nanmax(Y, 0), color=col, alpha=0.15, lw=0)
                ax.axhline(0.10, color=INK2, lw=1, ls=":")
                ax.text(1, 0.102, "drift_hi starts (0.10)", fontsize=8, color=INK2)
                if inj:
                    ax.axvline(inj - 0.5, color=INK2, lw=1, ls=":")
                ax.legend(frameon=False, fontsize=8, labelcolor=INK)
            _style(ax, f"S1 drift signals, A4 — {ds.upper()}", "round", "PSI")
        save(fig, "plot5_s1_mode_fpr_drift.png")

    # 6. seconds per round A4 vs A5
    if dss and any(static("A4", ds) and static("A5", ds) for ds in dss):
        fig, axs = plt.subplots(1, len(dss), figsize=(6 * len(dss), 4), squeeze=False)
        for ax, ds in zip(axs[0], dss):
            for arm, lab in (("A4", "A4 unbounded pool"), ("A5", "A5 bounded reservoir")):
                if static(arm, ds):
                    Y = np.vstack([rseries(r, "sec")[:min(len(x["rounds"]) for x in static(arm, ds))] for r in static(arm, ds)])
                    x = np.arange(1, Y.shape[1] + 1)
                    ax.plot(x, Y.mean(0), "-", color=COLOR[arm], lw=2, label=lab)
                    ax.fill_between(x, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), color=COLOR[arm], alpha=0.15, lw=0)
            ax.set_ylim(bottom=0)
            _style(ax, f"Seconds per round — {ds.upper()}", "round", "seconds")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        save(fig, "plot6_seconds_per_round.png")
    return made


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)       # nan-means over seeds/rounds with gaps
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables/main.md")
    ap.add_argument("--smoke", default="", help="aggregate reduced runs with this suffix (e.g. _smoke20000) instead of full runs")
    ap.add_argument("--filter", default="", help="only files whose name contains this")
    ap.add_argument("--plots", default="", help="directory for plots 1-6 (omit to skip)")
    a = ap.parse_args()

    G = load(a.results, a.smoke, a.filter)
    kind = f"reduced dev runs ({a.smoke.strip('_')})" if a.smoke else "full runs"
    trainfit = any(r["config"].get("scaler") == "train_fit" for v in G.values() for r in v)
    lines = [f"# UEFT-IDS results — {kind}", "", f"Source: `{a.results}/*.json`, {sum(map(len, G.values()))} runs. "
             "Test set evaluated once per run, after the stream (§0.4).", ""]
    if trainfit:
        lines += ["**Test-file scaling.** Sections 1–7 score the test file with the scaler fit on the TRAINING file "
                  "(standard practice; the training data and the whole online phase are unchanged). Section 8 scores the "
                  "same final models on the test file scaled by its own MinMaxScaler, as the AOC-IDS code does "
                  "(SPEC §2 G7) — use section 8 to compare with the paper.", ""]
    lines += main_tables(G) + paired_tables(G) + criteria_table(G) + shift_tables(G) + other_tables(G)
    if trainfit:
        Gp = {k: v for k, v in load(a.results, a.smoke, a.filter, protocol="per_split").items() if k[3] == "none"}
        mt, s3 = main_tables(Gp), "## 3. Stream: pseudo-label quality, triage, cost"
        sec = mt[:mt.index(s3) - 1] if s3 in mt else mt
        lines += ["", "# 8. Paper protocol: test file scaled per file (SPEC §2 G7), same final models", ""]
        lines += [x.replace("## 1. Test set, end of stream (static streams)", "## 8a. Test set (paper scaling)")
                  for x in sec]
        lines += [x.replace("## 4. Paired comparisons over seeds (§7.4)", "## 8b. Paired comparisons (paper scaling)")
                  .replace("## 5. Success criteria (§9)", "## 8c. Success criteria (§9, paper scaling)")
                  for x in paired_tables(Gp) + criteria_table(Gp)]
        lines += [x.replace("## 7. Other tagged runs (reproduction epochs, flip sweep, deviations)",
                            "## 8d. Other tagged runs (paper scaling)") for x in other_tables(Gp)]
    Gd = load(a.results, a.smoke, a.filter, protocol="deploy")
    if Gd:
        mt, s3 = main_tables(Gd), "## 3. Stream: pseudo-label quality, triage, cost"
        sec = mt[:mt.index(s3) - 1] if s3 in mt else mt
        lines += ["", "# 9. Deployment protocol: online adaptation on the paper's test file (prequential)", "",
                  "After the frozen scorings above, each run keeps adapting online on the test file (paper scaling), "
                  "in batches of `sample_interval`: every batch is predicted by the current model BEFORE the loop may "
                  "adapt on it, so each test row is scored once and test labels are never used for training. "
                  "Same row order for every arm of a seed. `seconds` = whole run.", ""]
        lines += [x.replace("## 1. Test set, end of stream (static streams)", "## 9a. Test set (deployment)")
                  for x in sec]
        lines += [x.replace("## 4. Paired comparisons over seeds (§7.4)", "## 9b. Paired comparisons (deployment)")
                  .replace("## 5. Success criteria (§9)", "## 9c. Success criteria (§9, deployment)")
                  for x in paired_tables(Gd) + criteria_table(Gd)]
        rows = []
        for (arm, ds, tag, shift), runs in sorted(Gd.items()):
            h1 = [r["final"]["deploy_halves"]["first_half"] for r in runs]
            h2 = [r["final"]["deploy_halves"]["second_half"] for r in runs]
            rows.append([arm, ds, str(len(runs))] + [ms([h[k] for h in hh]) for hh in (h1, h2) for k in ("f1", "fpr", "rec")])
        lines += ["", "## 9d. First vs second half of the deployment traffic", ""] + table(
            ["arm", "dataset", "n", "F1 1st half", "FPR 1st half", "recall 1st half",
             "F1 2nd half", "FPR 2nd half", "recall 2nd half"], rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    if a.plots:
        made = make_plots(G, Path(a.plots))
        print(f"wrote {len(made)} plots to {a.plots}: {', '.join(made)}")


if __name__ == "__main__":
    main()
