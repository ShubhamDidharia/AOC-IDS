"""results/*.json -> markdown table of final test metrics, mean ± SD over seeds (SPEC §7.4, §8).

Metrics are recomputed from the stored confusion counts. Reduced (smoke) runs are skipped unless --smoke selects them.
TODO(spec): plots 1-6 (§8) and Wilcoxon tests (§7.4) are added in Phase 7.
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

COLS = ["acc", "prec", "rec", "f1", "fpr", "fpr_at_95tpr", "auroc", "ece"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables/main.md")
    ap.add_argument("--filter", default="", help="only files whose name contains this")
    ap.add_argument("--smoke", default="", help="aggregate reduced runs with this suffix (e.g. _smoke20000) instead of full runs")
    a = ap.parse_args()

    groups = defaultdict(list)
    for p in sorted(Path(a.results).glob("*.json")):
        is_smoke = "_smoke" in p.name
        if (a.smoke and not p.stem.endswith(a.smoke)) or (not a.smoke and is_smoke) or a.filter not in p.name:
            continue
        r = json.loads(p.read_text())
        c, f = r["config"], r["final"]
        f = {**f, **from_counts(f["tp"], f["fp"], f["tn"], f["fn"])}
        key = (c["arm"], c["dataset"], c.get("tag", ""), c.get("shift", "none"))
        groups[key].append((c["seed"], f, r["rounds"]))

    lines = ["| arm | dataset | tag | shift | n | " + " | ".join(COLS) + " | last-round PL prec |",
             "|" + "---|" * (len(COLS) + 6)]
    for (arm, ds, tag, shift), runs in sorted(groups.items()):
        cells = []
        for col in COLS:
            v = np.array([f[col] for _, f, _ in runs if f.get(col) is not None], dtype=float)
            cells.append(f"{100*v.mean():.2f} ± {100*v.std(ddof=1) if len(v) > 1 else 0:.2f}" if len(v) else "–")
        pl = np.array([rs[-1]["pl_precision"] for _, _, rs in runs if rs])
        cells.append(f"{100*pl.mean():.2f}" if len(pl) else "–")
        lines.append(f"| {arm} | {ds} | {tag} | {shift} | {len(runs)} | " + " | ".join(cells) + " |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("All values in %, mean ± SD over seeds (test set, end of stream).\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
