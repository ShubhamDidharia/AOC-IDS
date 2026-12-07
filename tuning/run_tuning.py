"""Run-3 tuning runs: tuning seeds only, --stream_only (the test set is never evaluated). SPEC §7.3.

  python tuning/run_tuning.py nsl        # A0 + A3 probe r in R_GRID, seeds 101/102, full streams
  python tuning/run_tuning.py unsw       # needs tuning/ckpt/unsw_{101,102}_e800_cpu.pt
  python tuning/run_tuning.py summary    # pooled stream metrics -> tuning/summary.md
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tuning" / "results"
CKPT = ROOT / "tuning" / "ckpt"
SEEDS = (101, 102)
R_GRID = ("0.95", "0.97", "0.98")
UNSW = ["--epochs", "800", "--flip_percent", "0.05", "--sample_interval", "2784"]


def jobs(ds: str, extra_sets=None) -> list[list[str]]:
    base = ["--dataset", ds, "--stream_only", "--skip_existing", "--out", str(OUT), "--ckpt_dir", str(CKPT)]
    base += UNSW if ds == "unsw" else []
    J = []
    for s in SEEDS:
        J.append(["--preset", "A0", "--seeds", str(s), *base])
        for r in R_GRID:
            J.append(["--preset", "A3", "--decision", "probe", "--target_recall", r, "--tag", f"probe_r{r}",
                      "--seeds", str(s), *base])
        for tag, flags in (extra_sets or {}).items():
            J.append([*flags, "--tag", tag, "--seeds", str(s), *base])
    return J


def run(args, threads=2):
    env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    r = subprocess.run([sys.executable, "run.py", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if "STREAM" in l or "skip" in l.lower()]
    print(" ".join(args[:8]), "->", last[-1] if last else f"exit {r.returncode}: {r.stderr[-400:]}", flush=True)


def counts(p: Path) -> dict:
    r = json.loads(p.read_text(encoding="utf-8"))
    c = {k: sum(x["pl_counts"][k] for x in r["rounds"]) for k in ("tp", "fp", "tn", "fn")}
    acc = [x.get("accept_precision") for x in r["rounds"] if x.get("accept_precision") is not None]
    frac = [x["tier_frac"]["accept"] for x in r["rounds"] if x.get("tier_frac")]
    last = r["rounds"][-5:]
    lc = {k: sum(x["pl_counts"][k] for x in last) for k in ("tp", "fp", "tn", "fn")}
    return {"c": c, "last": lc, "acc_prec": sum(acc) / len(acc) if acc else None,
            "acc_frac": sum(frac) / len(frac) if frac else None}


def met(c):
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    return {"f1": 100 * 2 * tp / max(2 * tp + fp + fn, 1), "fpr": 100 * fp / max(fp + tn, 1),
            "rec": 100 * tp / max(tp + fn, 1)}


def summary():
    rows, groups = [], {}
    for p in sorted(OUT.glob("*.json")):
        name = p.stem
        parts = name.split("_")
        ds, seed = parts[1], parts[2]
        key = (ds, parts[0] + ("_" + "_".join(parts[3:]) if len(parts) > 3 else ""))
        groups.setdefault(key, []).append(counts(p))
    lines = ["| dataset | config | n | stream F1 | stream FPR | stream recall | last-5-rounds F1 / FPR | Accept frac | Accept prec |",
             "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for (ds, cfg), L in sorted(groups.items()):
        c = {k: sum(x["c"][k] for x in L) for k in ("tp", "fp", "tn", "fn")}
        lc = {k: sum(x["last"][k] for x in L) for k in ("tp", "fp", "tn", "fn")}
        m, ml = met(c), met(lc)
        af = [x["acc_frac"] for x in L if x["acc_frac"] is not None]
        ap = [x["acc_prec"] for x in L if x["acc_prec"] is not None]
        res[(ds, cfg)] = m
        lines.append(f"| {ds} | {cfg} | {len(L)} | {m['f1']:.2f} | {m['fpr']:.2f} | {m['rec']:.2f} | "
                     f"{ml['f1']:.2f} / {ml['fpr']:.2f} | {100 * sum(af) / len(af) if af else float('nan'):.1f} | "
                     f"{100 * sum(ap) / len(ap) if ap else float('nan'):.2f} |")
    txt = "\n".join(lines)
    (ROOT / "tuning" / "summary.md").write_text("# Tuning runs (stream only, tuning seeds)\n\n" + txt + "\n", encoding="utf-8")
    print(txt)
    return res


UNSW_SEEDS = (5009, 5010)     # run-2 Kaggle initial models copied to tuning/ckpt/*_cpu.pt (stream only)
UNSW_CANDIDATES = {"rec0.90": ("--target_recall", "0.90"), "rec0.95": ("--target_recall", "0.95"),
                   "fpr0.005": ("--target_fpr", "0.005"), "fpr0.01": ("--target_fpr", "0.01"),
                   "fpr0.02": ("--target_fpr", "0.02")}


def unsw_jobs() -> list[list[str]]:
    base = ["--dataset", "unsw", *UNSW, "--stream_only", "--skip_existing", "--out", str(OUT), "--ckpt_dir", str(CKPT)]
    return [["--preset", "A5", *flags, "--tag", tag, "--seeds", str(s), *base]
            for s in UNSW_SEEDS for tag, flags in UNSW_CANDIDATES.items()]


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "summary":
        summary()
    elif what == "unsw_a5":
        par = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        with ThreadPoolExecutor(par) as ex:
            list(ex.map(lambda a: run(a, threads=3), unsw_jobs()))
    else:
        par = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        with ThreadPoolExecutor(par) as ex:
            list(ex.map(run, jobs(what)))
