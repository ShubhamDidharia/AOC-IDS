"""Headline report: original AOC-IDS vs UEFT-IDS, ready to quote (results/tables/headline.md + CSVs).

  python scripts/report.py                       # full runs
  python scripts/report.py --smoke _smoke20000   # reduced dev runs

Columns per dataset (test set, end of stream, mean ± SD over seeds):
  AOC-IDS paper               numbers reported in the INFOCOM 2024 paper (acc, F1; FPR as estimated in SPEC §9)
  AOC-IDS original code       the unmodified online_training.py, run in this environment (results/original/)
  AOC-IDS reproduced (A0)     the same algorithm through run.py (bit-exact with the original on CPU, tests/)
  UEFT-IDS core (A3)          + posterior head, evidence, calibration, fuzzy triage
  UEFT-IDS full (A5)          + drift monitor, anchor tracking, bounded buffer
  Δ A5 − A0, p                paired over seeds (pp), Wilcoxon signed-rank
Also: per-seed table (original vs A0 vs A5), the UNSW epochs choice (G9) and the grid winner (§7.3).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate import load, rseries, wilcoxon_p  # noqa: E402

PAPER = {"nsl": {"acc": 88.90, "f1": 90.81, "fpr": 20.7}, "unsw": {"acc": 89.19, "f1": 90.14, "fpr": 11.3}}
CEILING = {"nsl": {"acc": 91.02, "f1": 92.36}, "unsw": {"acc": 89.67, "f1": 90.12}}   # SPEC §9 fully-labelled offline
ARMS = [("A0", "AOC-IDS reproduced (A0)"), ("A3", "UEFT-IDS core (A3)"), ("A5", "UEFT-IDS full (A5)")]
# (key, label, source, lower_is_better)
METRICS = [("acc", "Accuracy", "final", False), ("prec", "Precision", "final", False), ("rec", "Recall", "final", False),
           ("f1", "F1", "final", False), ("fpr", "False-positive rate", "final", True),
           ("tnr", "True-negative rate", "final", False), ("auroc", "AUROC", "final", False),
           ("fpr_at_95tpr", "FPR at 95 % TPR", "final", True), ("ece", "ECE (calibration error)", "final", True),
           ("pl_last", "Pseudo-label precision, last round", "stream", False),
           ("accept_prec", "Accept-tier precision (labels trained on)", "stream", False),
           ("sec_total", "Minutes per run", "final", True)]
COUNT_METRICS = {"acc", "prec", "rec", "f1", "fpr", "tnr"}


def value(run: dict, key: str):
    f = run["final"]
    if key == "pl_last":
        v = rseries(run, "pl_precision")
        return float(v[-1]) if len(v) else None
    if key == "accept_prec":
        v = rseries(run, "accept_precision")
        return float(np.nanmean(v)) if np.isfinite(v).any() else None
    if key == "sec_total":
        return f["sec_total"] / 6000 if f.get("sec_total") is not None else None   # minutes; fmt() multiplies by 100
    return f.get(key)


def fmt(vals, nd=2) -> str:
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float) * 100
    if not len(v):
        return "–"
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v.mean():.{nd}f}"


def load_original(results: Path) -> dict:
    out = {}
    for p in sorted((results / "original").glob("AOC_*.json")):
        if p.name.endswith(".partial.json"):
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        out[r["dataset"]] = {row["seed"]: row for row in r["seeds"]}
    return out


def headline(G: dict, orig: dict, ds: str, n_note: list | None, paper: bool = True,
             protocol: str = "") -> tuple[list[str], list[dict]]:
    runs = {a: G.get((a, ds, "", "none"), []) for a, _ in ARMS}
    if not any(runs.values()) and ds not in orig:
        return [], []
    if n_note is not None:
        for a, _ in ARMS:
            n_note.append(f"{ds.upper()} {a}: n = {len(runs[a])}")
    o = orig.get(ds, {})          # the unmodified-script column is shown only if that run exists
    hdr = ["Metric (%, test set)"] + (["AOC-IDS paper"] if paper else []) + (["AOC-IDS original code"] if o else []) + \
          [lab for _, lab in ARMS] + ["Δ A5 − A0 (pp)", "p (Wilcoxon)"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    csv_rows = []
    for key, label, src, lower in METRICS:
        pv = PAPER[ds].get(key)
        pcell = "–" if pv is None else (f"≈ {pv:.1f}" if key == "fpr" else f"{pv:.2f}")
        ocell = fmt([row[key] for row in o.values()]) if key in COUNT_METRICS and o else "–"
        cells = [fmt([value(r, key) for r in runs[a]]) for a, _ in ARMS]
        a0 = {r["seed"]: value(r, key) for r in runs["A0"]}
        a5 = {r["seed"]: value(r, key) for r in runs["A5"]}
        d = np.array([100 * (a5[s] - a0[s]) for s in sorted(set(a0) & set(a5))
                      if a0[s] is not None and a5[s] is not None and np.isfinite(a0[s]) and np.isfinite(a5[s])])
        dcell = f"{d.mean():+.2f}" + (" ✓" if len(d) and ((d.mean() < 0) == lower) and abs(d.mean()) > 0 else "") \
            if len(d) else "–"
        p = wilcoxon_p(d) if len(d) else np.nan
        lines.append(f"| {label} | " + (f"{pcell} | " if paper else "") + (f"{ocell} | " if o else "")
                     + " | ".join(cells) + f" | {dcell} | " + (f"{p:.3f}" if np.isfinite(p) else "–") + " |")
        csv_rows.append({"dataset": ds, "test_scaling": protocol, "metric": label, "paper": pv if paper else None,
                         "original_code": ocell,
                         **{lab: c for (_, lab), c in zip(ARMS, cells)}, "delta_A5_minus_A0_pp": dcell,
                         "p_wilcoxon": None if not np.isfinite(p) else round(p, 4)})
    return lines, csv_rows


def per_seed(G: dict, orig: dict) -> tuple[list[str], list[dict]]:
    hdr = ["dataset", "seed", "original: acc / F1 / FPR", "A0: acc / F1 / FPR", "original = A0 (counts)",
           "A5: acc / F1 / FPR"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    rows = []
    for ds in ("nsl", "unsw"):
        a0 = {r["seed"]: r["final"] for r in G.get(("A0", ds, "", "none"), [])}
        a5 = {r["seed"]: r["final"] for r in G.get(("A5", ds, "", "none"), [])}
        o = orig.get(ds, {})
        for s in sorted(set(a0) | set(a5) | set(o)):
            def trip(f):
                return f"{100 * f['acc']:.2f} / {100 * f['f1']:.2f} / {100 * f['fpr']:.2f}" if f else "–"
            same = "–"
            if s in o and s in a0:
                same = "identical" if all(o[s][k] == a0[s][k] for k in ("tp", "fp", "tn", "fn")) else \
                    f"differs (FP {o[s]['fp']} vs {a0[s]['fp']})"
            lines.append(f"| {ds} | {s} | {trip(o.get(s))} | {trip(a0.get(s))} | {same} | {trip(a5.get(s))} |")
            rows.append({"dataset": ds, "seed": s, **{f"{n}_{k}": (f or {}).get(k) for n, f in
                                                       (("original", o.get(s)), ("A0", a0.get(s)), ("A5", a5.get(s)))
                                                       for k in ("acc", "prec", "rec", "f1", "fpr", "tp", "fp", "tn", "fn")}})
    return lines, rows


def pitman_morgan_p(x, y) -> float:
    """Two-sided Pitman-Morgan test of equal variances for PAIRED samples (same seeds): corr(x+y, x-y) = 0."""
    from scipy.stats import t as tdist
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 4 or np.std(x + y) == 0 or np.std(x - y) == 0:
        return float("nan")
    r = float(np.corrcoef(x + y, x - y)[0, 1])
    tt = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r))
    return float(2 * tdist.sf(abs(tt), n - 2))


def stability(G: dict, ds: str) -> list[str]:
    """Spread over seeds, A0 vs A5 (paired seeds): SD, worst seed, paired variance test."""
    a0 = {r["seed"]: r["final"] for r in G.get(("A0", ds, "", "none"), [])}
    a5 = {r["seed"]: r["final"] for r in G.get(("A5", ds, "", "none"), [])}
    seeds = sorted(set(a0) & set(a5))
    if len(seeds) < 3:
        return []
    out = ["| metric | A0 SD | A5 SD | SD ratio A0/A5 | A0 worst seed | A5 worst seed | p (Pitman-Morgan, paired) |",
           "|---|---|---|---|---|---|---|"]
    for k, lab, lower in (("acc", "Accuracy", False), ("f1", "F1", False), ("fpr", "False-positive rate", True),
                          ("rec", "Recall", False)):
        x, y = (np.array([100 * d[s][k] for s in seeds]) for d in (a0, a5))
        worst = (lambda v: v.max()) if lower else (lambda v: v.min())
        p = pitman_morgan_p(x, y)
        out.append(f"| {lab} | {x.std(ddof=1):.2f} | {y.std(ddof=1):.2f} | {x.std(ddof=1) / max(y.std(ddof=1), 1e-9):.1f}× | "
                   f"{worst(x):.2f} | {worst(y):.2f} | {p:.3f} |" if np.isfinite(p) else "| – |")
    return out


def g7_note(G: dict, ds: str) -> list[str]:
    """SPEC §2 G7 side note: the same final model scored on the test file scaled per split (paper) vs train-fit."""
    rows = []
    for arm in ("A0", "A5"):
        runs = [r for r in G.get((arm, ds, "trainfit", "none"), []) if "per_split_test" in r["final"]]
        if not runs:
            continue
        for k, lab in (("acc", "accuracy"), ("f1", "F1"), ("fpr", "FPR"), ("rec", "recall"), ("auroc", "AUROC")):
            ps, tf = [r["final"]["per_split_test"].get(k) for r in runs], [r["final"].get(k) for r in runs]
            rows.append(f"| {arm} | {lab} | {len(runs)} | {fmt(ps)} | {fmt(tf)} |")
    if not rows:
        return []
    return ["| arm | metric | n | test scaled per split (paper, SPEC default) | test scaled with the train scaler |",
            "|---|---|---|---|---|"] + rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--smoke", default="")
    ap.add_argument("--out", default="results/tables/headline.md")
    a = ap.parse_args(argv)
    res = ROOT / a.results if not Path(a.results).is_absolute() else Path(a.results)
    G = load(str(res), a.smoke)
    Gp = load(str(res), a.smoke, protocol="per_split")
    Gd = load(str(res), a.smoke, protocol="deploy")
    trainfit = any(r["config"].get("scaler") == "train_fit" for v in G.values() for r in v)
    orig = load_original(res)
    kind = f"reduced dev runs ({a.smoke.strip('_')})" if a.smoke else "full runs"
    md = [f"# Headline: original AOC-IDS vs UEFT-IDS — {kind}", "",
          "Test set, evaluated once after the stream; mean ± SD over seeds; all values in % except minutes. "
          "Paper FPR is the SPEC §9 estimate (the paper reports accuracy and F1). Δ is paired over seeds; "
          "✓ marks a change in the better direction (no significance implied: with n seeds the smallest possible "
          "two-sided Wilcoxon p is 2/2^n, 0.0625 for n = 5, 0.0078 for n = 8).", ""]
    if trainfit:
        md += ["**Two test protocols, same final models.** (A) *Paper protocol:* the AOC-IDS code scales the test file "
               "with a MinMaxScaler fit on the test file itself (SPEC §2 G7) — compare these numbers with the paper. "
               "(B) *Train-fit scaling:* the test file is scaled with the scaler fit on the training file (standard "
               "practice; no test statistics used). Training data and the whole online phase are identical in both; "
               "only the final scoring of the test file differs. Every arm, A0 included, is scored both ways.", ""]
    tfs = {r.get("config", {}).get("input_tf", "none") for g in G.values() for r in (g if isinstance(g, list) else [])}
    if "log1p" in tfs:
        md += ["**Inputs.** The UEFT-IDS arms read log(1 + x) of every raw feature before the same MinMax scaling "
               "(run 6; chosen on stream labels only, `results/PROGRESS.md`). A0 reads the paper's inputs. Both are "
               "scaled by the same protocol in each block below.", ""]
    blocks = ([("per_split", Gp, "A. Paper protocol (test file scaled on its own) — compare with the paper", True),
               ("train_fit", G, "B. Train-fit test scaling (scaler fit on the training file only)", False)]
              if trainfit else [("per_split", G, "", True)])
    if Gd:
        blocks.append(("deploy", Gd, "C. Deployment protocol: online adaptation on the paper's test file "
                                     "(prequential; each row predicted before any update; no test labels in training)",
                       False))
        md += ["**(C) Deployment protocol.** After A and B, each run keeps adapting online on the paper-scaled test "
               "file exactly as on the stream (A0: its pseudo-labels + RandomFlip; UEFT: the trust gate). Every batch "
               "is predicted by the current model before the run may adapt on it (test-then-train), so each test "
               "row is scored once and its label is never used for training. This is the online-IDS setting both "
               "methods are designed for; the paper itself scores a frozen model (A).", ""]
    all_csv, notes = [], []
    summ = []
    for ds in ("nsl", "unsw"):
        for proto, GG, _, _ in blocks:
            a0, a5 = GG.get(("A0", ds, "", "none"), []), GG.get(("A5", ds, "", "none"), [])
            if not (a0 and a5):
                continue
            parts = []
            for key, label in (("f1", "F1"), ("fpr", "FPR"), ("acc", "accuracy"), ("ece", "ECE")):
                m0, m5 = (100 * np.mean([r["final"][key] for r in rr]) for rr in (a0, a5))
                parts.append(f"{label} {m0:.2f} → {m5:.2f} ({m5 - m0:+.2f} pp)")
            o = orig.get(ds) if proto == "per_split" else None
            ostr = (f"; unmodified original code: acc {100 * np.mean([r['acc'] for r in o.values()]):.2f}, "
                    f"F1 {100 * np.mean([r['f1'] for r in o.values()]):.2f}, FPR {100 * np.mean([r['fpr'] for r in o.values()]):.2f}"
                    if o else "")
            pstr = (f". Paper: acc {PAPER[ds]['acc']:.2f}, F1 {PAPER[ds]['f1']:.2f}{ostr}" if proto == "per_split" else "")
            which = {"per_split": " [paper protocol]", "train_fit": " [train-fit scaling]",
                     "deploy": " [deployment protocol]"}[proto] if trainfit else ""
            summ.append(f"- **{ds.upper()}**{which} (AOC-IDS A0 → UEFT-IDS A5, {min(len(a0), len(a5))} paired seed(s)): "
                        + ", ".join(parts) + pstr + ".")
    if summ:
        md += ["**Summary**", ""] + summ + [""]
    for ds in ("nsl", "unsw"):
        first = True
        for proto, GG, title, paper in blocks:
            lines, rows = headline(GG, orig if proto == "per_split" else {}, ds, notes if first else None,
                                   paper=paper, protocol=proto)
            if not lines:
                continue
            if first:
                md += [f"## {'NSL-KDD' if ds == 'nsl' else 'UNSW-NB15'}", ""]
            first = False
            md += ([f"### {title}", ""] if title else []) + lines + [""]
            all_csv += rows
            a5 = GG.get(("A5", ds, "", "none"), [])
            over = [k for k in ("acc", "f1") if a5 and 100 * np.mean([r["final"][k] for r in a5]) > CEILING[ds][k]]
            if over:
                md += [f"**SPEC §9 check:** A5 mean {' and '.join(over)} exceed the paper's fully-labelled offline "
                       f"ceiling ({CEILING[ds]['acc']:.2f} / {CEILING[ds]['f1']:.2f}, itself scored with the paper's "
                       f"test scaling). Leakage audit: `results/AUDIT.md`.", ""]
            st_lines = stability(GG, ds)
            if st_lines:
                md += [f"#### Stability over seeds ({ds.upper()}, A0 vs A5, same seeds)", "",
                       "Same initial model per seed in both arms, so the variance test is paired (Pitman-Morgan).", ""]                     + st_lines + [""]
        gl = g7_note(G, ds)
        if gl:
            md += [f"### Side note: test-file scaling (SPEC §2 G7, {ds.upper()})", "",
                   "Runs tagged `trainfit` score the same final model on both versions of the test file.", ""] + gl + [""]
    G = Gp                      # per-seed check against the unmodified original code: the paper's scaling
    lines, seed_rows = per_seed(G, orig)
    md += ["## Per seed: unmodified original code vs reproduction (A0) vs UEFT-IDS full (A5)", "",
           "`identical` = same test confusion counts. Small differences on GPU can come from non-deterministic "
           "CUDA kernels; on CPU the two are bit-exact (tests/test_regression.py).", ""] + lines + [""]
    ep = res / "unsw_epochs.json"
    if ep.exists():
        e = json.loads(ep.read_text(encoding="utf-8"))
        md += [f"**UNSW initial epochs (SPEC §2 G9):** {e['chosen']} — chosen as closest to the paper's A0 accuracy/F1: "
               + "; ".join(f"{k} epochs: acc {v['acc']:.2f}, F1 {v['f1']:.2f}" for k, v in e["scores"].items()), ""]
    gw = res / "grid" / "winner.json"
    if gw.exists():
        w = json.loads(gw.read_text(encoding="utf-8"))
        md += [f"**Hyperparameters (§7.3 grid, stream ground truth only):** {w['chosen']}"
               + ("" if w.get("from_grid") else " — no grid config reached A0's stream F1, SPEC defaults kept")
               + f" ({w.get('n_configs')} configs, seeds {w.get('seeds')}, stream_limit {w.get('stream_limit') or 'full'}).", ""]
    prev = res / "previous" / "run2"            # run 2 = the SPEC 1-D mixture head (kept by kaggle_runner.import_results)
    if prev.is_dir() and not a.smoke:
        P = load(str(prev), "")
        rows = []
        for ds in ("nsl", "unsw"):
            for arm in ("A3", "A5"):
                old, new = P.get((arm, ds, "", "none"), []), G.get((arm, ds, "", "none"), [])
                if new:
                    rows.append(f"| {ds.upper()} | {arm} | " + " | ".join(
                        f"{fmt([value(r, k) for r in old])} → {fmt([value(r, k) for r in new])}"
                        for k in ("acc", "f1", "fpr")) + " |")
        if rows:
            md += ["## Decision head: run 2 (SPEC 1-D mixture) → run 3 (X0 probe), test set", "",
                   "| dataset | arm | accuracy | F1 | FPR |", "|---|---|---|---|---|"] + rows + [""]
    md += ["Runs per column: " + "; ".join(notes) + ".", "",
           "Full ablation (A0–A6), paired tests, §9 criteria, shift streams and deviations: `results/tables/main.md`."]
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    for name, rows in (("headline.csv", all_csv), ("per_seed.csv", seed_rows)):
        if rows:
            with open(out.parent / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
