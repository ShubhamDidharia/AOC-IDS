"""SPEC §7.3 hyperparameter grid (replaces PSO/GA). NEVER touches the test set for selection.

  python scripts/grid.py                         # full stream, tuning seeds 101,102, NSL
  python scripts/grid.py --stream_limit 20000    # reduced (dev) grid

* Data: tuning seeds {101, 102} (not reporting seeds), NSL only. Arm: A5 (the full method; buffer_mult only
  matters with the bounded buffer, SPEC §7.3 "the last only from Phase 5").
* Grid: tau_acc ∈ {0.4, 0.5, 0.6} × conf_hi_a ∈ {0.5, 0.6, 0.7} × buffer_mult ∈ {0.1, 0.2, 0.3} (27 configs).
  DEVIATION: the spec lists buffer_mult ∈ {2, 3, 4}; on NSL those caps never bind before the last round
  (results/PROGRESS.md, Phase 5), so the axis would be inert. The values bracket the frozen A5 value 0.2.
* Selection metric (computed from STREAM ground truth only, pooled over all rounds and both seeds):
  lowest stream FPR among configs whose stream F1 ≥ A0's stream F1 on the same seeds. If none qualifies,
  the SPEC defaults are kept. Ties → the config closest to the defaults.
* Output: results/grid/*.json (one per config × seed; reruns skip existing files), results/tables/grid.md,
  results/grid/winner.json ({"flags": [...], ...}). scripts/run_arms.sh appends the winner's flags to every arm.
  Afterwards freeze the winner in ueft/config.py with a comment (SPEC §7.3) and reuse it unchanged for UNSW.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ueft.metrics import from_counts  # noqa: E402

TAU_ACC = (0.4, 0.5, 0.6)
CONF_HI_A = (0.5, 0.6, 0.7)
BUFFER_MULT = (0.1, 0.2, 0.3)
DEFAULT = {"tau_acc": 0.5, "conf_hi_a": 0.6, "buffer_mult": 0.2}
TUNING_SEEDS = "101,102"


def tag_of(c: dict) -> str:
    return f"grid_t{c['tau_acc']}_c{c['conf_hi_a']}_m{c['buffer_mult']}"


def stream_metrics(paths: list[Path]) -> dict:
    """Pooled pseudo-label confusion over all rounds of all given runs (stream ground truth, SPEC §2 G1)."""
    tot = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for p in paths:
        for r in json.loads(p.read_text(encoding="utf-8"))["rounds"]:
            for k in tot:
                tot[k] += r["pl_counts"][k]
    return {**tot, **from_counts(**tot)}


def result_files(out: Path, arm: str, seeds, tag: str, limit: int) -> list[Path]:
    sfx = f"_smoke{limit}" if limit else ""
    return [out / f"{arm}_nsl_{s}{'_' + tag if tag else ''}{sfx}.json" for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=TUNING_SEEDS)
    ap.add_argument("--stream_limit", type=int, default=0)
    ap.add_argument("--out", default="results/grid")
    ap.add_argument("--cuda", default="0")
    ap.add_argument("--select_only", action="store_true", help="only (re)select from existing result files")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # Windows consoles default to cp1252

    import run  # noqa: E402  (repo root on sys.path)

    seeds = [int(s) for s in a.seeds.split(",")]
    out = ROOT / a.out
    common = ["--dataset", "nsl", "--seeds", a.seeds, "--out", str(out), "--cuda", a.cuda, "--skip_existing"]
    if a.stream_limit:
        common += ["--stream_limit", str(a.stream_limit)]
    configs = [dict(zip(DEFAULT, v)) for v in itertools.product(TAU_ACC, CONF_HI_A, BUFFER_MULT)]

    if not a.select_only:
        run.main(["--preset", "A0", *common])                                   # the F1 bar
        for i, c in enumerate(configs, 1):
            print(f"[grid {i}/{len(configs)}] {c}", flush=True)
            run.main(["--preset", "A5", *common, "--tag", tag_of(c),
                      "--tau_acc", str(c["tau_acc"]), "--conf_hi_a", str(c["conf_hi_a"]),
                      "--buffer_mult", str(c["buffer_mult"])])

    base = stream_metrics(result_files(out, "A0", seeds, "", a.stream_limit))
    rows = []
    for c in configs:
        files = result_files(out, "A5", seeds, tag_of(c), a.stream_limit)
        if not all(p.exists() for p in files):
            continue
        m = stream_metrics(files)
        dist = sum(abs(c[k] - DEFAULT[k]) / DEFAULT[k] for k in DEFAULT)
        rows.append({**c, "f1": m["f1"], "fpr": m["fpr"], "ok": m["f1"] >= base["f1"], "dist": dist})
    ok = [r for r in rows if r["ok"]]
    win = min(ok, key=lambda r: (round(r["fpr"], 6), r["dist"])) if ok else None
    chosen = {k: (win or DEFAULT)[k] for k in DEFAULT}

    lines = ["# §7.3 grid — A5, NSL, tuning seeds " + a.seeds + (f", stream_limit {a.stream_limit}" if a.stream_limit else ", full stream"),
             "", "Stream metrics pooled over all rounds and seeds, from stream ground truth only (no test set).",
             f"A0 stream F1 = {100 * base['f1']:.2f}, FPR = {100 * base['fpr']:.2f}. "
             "Eligible: stream F1 ≥ A0's. Winner: lowest stream FPR among eligible (ties → closest to defaults).", "",
             "| tau_acc | conf_hi_a | buffer_mult | stream F1 | stream FPR | eligible | winner |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["fpr"]):
        lines.append(f"| {r['tau_acc']} | {r['conf_hi_a']} | {r['buffer_mult']} | {100 * r['f1']:.2f} | {100 * r['fpr']:.2f} | "
                     f"{'yes' if r['ok'] else 'no'} | {'**winner**' if win is r else ''} |")
    lines += ["", f"Chosen: {chosen}" + ("" if win else " (no config reached A0's stream F1 → SPEC defaults kept)"),
              f"Configs evaluated: {len(rows)} / {len(configs)}."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.out == "results/grid":                                # the real grid (full or reduced) goes to tables/
        tbl = ROOT / "results/tables/grid.md"
        tbl.parent.mkdir(parents=True, exist_ok=True)
        tbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    flags = [f"--{k}={v}" for k, v in chosen.items()]
    (out / "winner.json").write_text(json.dumps({"chosen": chosen, "flags": flags, "from_grid": bool(win),
                                                 "a0_stream": base, "n_configs": len(rows),
                                                 "seeds": seeds, "stream_limit": a.stream_limit}, indent=1),
                                     encoding="utf-8")
    print("\n".join(lines))
    print("winner flags:", " ".join(flags))


if __name__ == "__main__":
    main()
