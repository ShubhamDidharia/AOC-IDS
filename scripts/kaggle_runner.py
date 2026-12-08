"""Job runner for the final experiment (Kaggle notebook or local): phases, parallel workers, time budget, resume.

Each job is one `run.py` invocation for ONE seed (or one run of the unmodified `online_training.py`), so work is
saved run by run and a later session resumes where this one stopped (finished result files are skipped).

Phases, in priority order (any subset), on `Settings.datasets`. Default = the run-6 plan: UNSW-NB15 only (user
decision 2026-12-07), phases core (A0, A3, A5) and ablation (A1, A4). The UEFT presets read log1p inputs and train
their own `ueft_epochs` (400) initial model per seed; A0 keeps the paper's inputs and run 5's 800-epoch models.
Every run uses `Settings.scaler` = train_fit and ALSO scores the same final model on the paper's per-file-scaled test
file (final.per_split_test). With `Settings.deploy`, static untagged runs of DEPLOY_ARMS (A0, A3, A5) then keep
adapting online on the paper-scaled test file, test-then-train, never using its labels (final.deploy, protocol C).
Results of an earlier run are reused only if scaler and input transform match the current presets (40 runs,
~2.7 h runner time on Kaggle T4 x2 with 4 workers, results/REPRO.md).
  baseline    (optional, off by default) unmodified online_training.py (NSL, UNSW) and A0 UNSW at every candidate
              initial-epoch setting (SPEC §2 G9). Done once on Kaggle (2026-12-06): G9 -> 800, see results/unsw_epochs.json
  grid        §7.3 grid (scripts/grid.py configs) on tuning seeds 101/102 → winner flags for every later run
  core        A0, A3, A5, both datasets, all `seeds` (the headline numbers)
  ablation    A1, A4, A6 on NSL and `ablation_unsw_arms` on UNSW, `ablation_seeds` (default: all `seeds`)
  shift       S1 benign_holdout (both datasets) and S2 family_holdout (NSL only), `aux_seeds`
  operating   A5 at X0 FPR budgets `operating_fprs` (0.01, 0.02), all `seeds`: operating-point trade-off (run 5)
  analyst     A4 + review_budget 0.10 on S1 NSL (USES stream labels, reported separately), `aux_seeds`
  deviations  spec setting next to each recorded deviation (NSL), `dev_seeds`
  g7          SPEC §2 G7 side note: A0, A5 with --scaler train_fit, all `seeds` (also scores per-split, same model)
  sweep       A0 flip_percent sweep (NSL), `aux_seeds`; flip 0.2 is the core A0 run itself
  (grid and sweep are not in the default plan any more: the run-3 head and gate settings were tuned locally on the
   tuning seeds' streams (tuning/, results/PROGRESS.md), and the A0 flip sweep is imported from run 2.)
Only the grid is a barrier (its winner feeds every later run); all later phases go into ONE queue in this order,
so workers never sit idle at the tail of a phase.

Parallelism: N workers, each a subprocess with its own GPU (round-robin over usable GPUs) and few BLAS threads.
Two jobs that would train the same initial checkpoint (same dataset, seed, epochs, shift) never start together.
Time budget: no job is started if it is not expected to finish before `budget_h`; at `hard_stop_h` running jobs
are killed (their results are simply missing and are redone next session).

Crash safety: after every finished run (at most once a minute) everything needed to resume - results/, ckpt/,
runner_state.json - is written atomically to the `snapshot` zip. With `push_dataset` (and Kaggle API credentials in
the environment) that zip is also uploaded as a new version of a private Kaggle Dataset every `push_every_min`
minutes and at the end, so it survives even a reset of the whole session. Add that dataset as input to resume.

CLI: `python scripts/kaggle_runner.py --settings settings.json` (any Settings field) - the notebook starts it as a
detached process, so a kernel restart does not stop the runs; `runner.pid` marks a live runner.

The UNSW epochs choice (G9) uses TEST accuracy/F1 versus the paper — it is a reproduction choice for the baseline
that the spec prescribes, not tuning of the method (the method's hyperparameters come from the grid, stream only).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PAPER = {"nsl": {"acc": 88.90, "f1": 90.81}, "unsw": {"acc": 89.19, "f1": 90.14}}
UNSW_FLAGS = ["--flip_percent", "0.05", "--sample_interval", "2784"]          # README command (G9)
FULL_STREAM = {"nsl": 100_779, "unsw": 140_273}                               # rows in the unlabelled stream
EST_SEC = {"nsl": 480.0, "unsw": 3000.0}        # first guess, seconds per full-stream run (refined as runs finish)
ALL_PHASES = ["baseline", "grid", "core", "ablation", "shift", "operating", "analyst", "deviations", "g7", "sweep"]
DEFAULT_PHASES = ["core", "ablation"]   # on Settings.datasets (UNSW); run 6 (shift, operating: run 5, original inputs)
# Run 4 (2026-12-07) added 3 reporting seeds (n = 5 cannot give a two-sided Wilcoxon p below 0.0625). Run 5 keeps
# the 8 seeds; its initial models are run 4's (import_results).
SEEDS_RUN4 = (5009, 5010, 5011, 5012, 5013, 5014, 5015, 5016)
RUN_ID = "run6-log1p"           # results/RUN_ID; results of an earlier run id are imported selectively
DEPLOY_ARMS = ("A0", "A3", "A5")   # run 6: static runs of these arms also run the deployment phase (--deploy)
PREVIOUS_DIR = "previous"       # results/previous/<run id>/: earlier run's results, kept for the record
STATE_FILE = "runner_state.json"
PID_FILE = "runner.pid"


@dataclass
class Settings:
    seeds: list = field(default_factory=lambda: list(SEEDS_RUN4))
    aux_seeds: list = field(default_factory=lambda: [5009, 5010, 5011])     # shift/analyst/sweep
    ablation_seeds: list | None = None      # None = `seeds` (run 3: all 5 seeds for the ablation arms)
    dev_seeds: list = field(default_factory=lambda: [5009, 5010])           # deviations
    phases: list = field(default_factory=lambda: list(DEFAULT_PHASES))
    run_original: dict = field(default_factory=lambda: {"nsl": True, "unsw": True})
    unsw_epochs: object = 800               # G9 result of the 2026-12-06 Kaggle run; "auto" redoes the choice
    ueft_epochs: int = 400                  # run 6: UEFT arms' initial epochs on UNSW (log1p inputs; A0 keeps unsw_epochs)
    unsw_epoch_options: tuple = (800, 300)
    grid_limit: int = 20_000                # stream rows per grid run (0 = full stream)
    grid_seeds: tuple = (101, 102)
    include_a2: bool = False
    datasets: list = field(default_factory=lambda: ["unsw"])   # run 3: UNSW-NB15 only (user decision 2026-12-07)
    ablation_unsw_arms: tuple = ("A1", "A4")   # run 6: A6 (stretch, no gain in runs 3-5) left out for time
    shift_arms: tuple = ("A3", "A4")        # run 5: S1 A0 runs are reused from run 4 (import_results)
    scaler: str = "train_fit"               # run 5: test file scaled with the TRAIN scaler (+ per-file score too)
    deploy: bool = True                     # run 6: DEPLOY_ARMS' static runs add the prequential deployment phase
    operating_fprs: tuple = ("0.01", "0.02")  # run 5 sensitivity: A5 at other X0 FPR budgets (headline stays 0.005)
    sweep_flips: tuple = ("0", "0.1", "0.3")
    n_parallel: int = 4
    threads: int = 1
    gpus: list = field(default_factory=list)    # usable GPU indices as strings; [] = CPU
    budget_h: float = 11.0                  # safety net for Kaggle's 12 h session limit only: the default plan
    hard_stop_h: float = 11.5               # finishes by itself in ~3.2-3.5 h (estimate in results/REPRO.md)
    stream_limit: int = 0                   # >0 only for quick tests of the pipeline itself
    out: str = "results"
    snapshot: str = ""                      # zip refreshed after finished runs ("" = off)
    push_dataset: str = ""                  # "user/slug" of a private Kaggle Dataset to upload the snapshot to
    push_every_min: float = 20.0


@dataclass
class Job:
    name: str
    phase: str
    cmd: list
    out: Path
    ds: str
    frac: float = 1.0
    key: tuple | None = None
    blocking: bool = True
    kind: str = "run"
    post: object = None          # callable(job, log_path) -> bool
    attempts: int = 0
    ckpt: Path | None = None     # initial checkpoint this job loads or trains


# ---------------------------------------------------------------------------------------------- job builders
def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def run_job(S: Settings, st: dict, phase: str, arm: str, ds: str, seed: int, *, tag: str = "", shift: str = "none",
            extra: tuple = (), limit: int | None = None, out: str | None = None, epochs: int | None = None,
            use_grid: bool = True) -> Job:
    from run import result_path
    from ueft.config import parse_config
    from ueft.loop import ckpt_path

    limit = S.stream_limit if limit is None else limit
    args = ["--preset", arm, "--dataset", ds, "--seeds", str(seed)]
    if ds == "unsw":
        if epochs is None and arm != "A0" and S.ueft_epochs:
            epochs = S.ueft_epochs                      # run 6: log1p initial model, 400 epochs (results/PROGRESS.md)
        args += ["--epochs", str(epochs or st["unsw_epochs"]), *UNSW_FLAGS]
    if shift != "none":
        args += ["--shift", shift]
    if tag:
        args += ["--tag", tag]
    if limit:
        args += ["--stream_limit", str(limit)]
    args += ["--out", str(_abs(out or S.out))]
    if S.scaler != "per_split" and phase != "grid":
        args += ["--scaler", S.scaler]
    if S.deploy and arm in DEPLOY_ARMS and shift == "none" and not tag and phase in ("core", "ablation"):
        args += ["--deploy"]
    if use_grid:
        args += list(st.get("grid_flags", []))
    args += list(extra)                                 # after the grid flags: explicit settings win
    cfg = parse_config(args)
    frac = min(1.0, limit / FULL_STREAM[ds]) if limit else 1.0
    name = result_path(cfg, seed).stem
    return Job(name=name, phase=phase, ds=ds, frac=frac, key=(ds, seed, cfg.epochs, shift, cfg.input_tf),
               cmd=[sys.executable, "-u", "run.py", *args, "--cuda", "0", "--skip_existing"],
               out=_abs(result_path(cfg, seed)), ckpt=_abs(ckpt_path(cfg, seed, "cuda" if S.gpus else "cpu")))


def original_job(S: Settings, ds: str) -> Job:
    cmd = [sys.executable, "-u", "online_training.py", "--dataset", ds, "--cuda", "0"]
    if ds == "unsw":
        cmd += ["--epochs", "800", "--epoch_1", "1", *UNSW_FLAGS]                # README command
    return Job(name=f"original_{ds}", phase="baseline", ds=ds, frac=5.0, blocking=False, kind="original",
               cmd=cmd, out=_abs(S.out) / "original" / f"AOC_{ds}.json", post=_post_original)


_CM = re.compile(r"Confusion matrix\s*\[\[\s*(\d+)\s+(\d+)\s*\]\s*\[\s*(\d+)\s+(\d+)\s*\]\]")


def parse_original_log(text: str, first_seed: int = 5009) -> list[dict]:
    """Final test confusion matrices printed by utils.score_detail(if_print=True), one per seed, in seed order."""
    from ueft.metrics import from_counts
    rows = []
    for i, m in enumerate(_CM.finditer(text)):
        tn, fp, fn, tp = map(int, m.groups())
        rows.append({"seed": first_seed + i, "tp": tp, "fp": fp, "tn": tn, "fn": fn, **from_counts(tp, fp, tn, fn)})
    return rows


def _post_original(job: Job, log: Path) -> bool:
    rows = parse_original_log(log.read_text(encoding="utf-8", errors="replace"))
    job.out.parent.mkdir(parents=True, exist_ok=True)
    out = job.out if len(rows) == 5 else job.out.with_suffix(".partial.json")   # partial: redo next session
    out.write_text(json.dumps({"dataset": job.ds, "script": "online_training.py (unmodified)",
                                   "cmd": " ".join(job.cmd[1:]), "seeds": rows}, indent=1), encoding="utf-8")
    return len(rows) == 5


def build_phase(name: str, S: Settings, st: dict) -> list[Job]:
    J = []
    if name == "baseline":
        if S.stream_limit == 0:
            J += [original_job(S, ds) for ds in ("nsl", "unsw") if S.run_original.get(ds)]
        opts = S.unsw_epoch_options if S.unsw_epochs == "auto" else (int(S.unsw_epochs),)
        for seed in S.seeds:
            J.append(run_job(S, st, name, "A0", "nsl", seed))
            for e in opts:
                J.append(run_job(S, st, name, "A0", "unsw", seed, tag=f"e{e}", epochs=e))
    elif name == "grid":
        from grid import BUFFER_MULT, CONF_HI_A, DEFAULT, TAU_ACC, tag_of
        import itertools
        for seed in S.grid_seeds:
            J.append(run_job(S, st, name, "A0", "nsl", seed, limit=S.grid_limit, out=f"{S.out}/grid", use_grid=False))
        for v in itertools.product(TAU_ACC, CONF_HI_A, BUFFER_MULT):
            c = dict(zip(DEFAULT, v))
            for seed in S.grid_seeds:
                J.append(run_job(S, st, name, "A5", "nsl", seed, limit=S.grid_limit, out=f"{S.out}/grid",
                                 tag=tag_of(c), use_grid=False,
                                 extra=("--tau_acc", str(c["tau_acc"]), "--conf_hi_a", str(c["conf_hi_a"]),
                                        "--buffer_mult", str(c["buffer_mult"]))))
    elif name == "core":
        # A0 UNSW first: it trains each seed's 800-epoch initial model (the longest jobs), the rest fill around it
        J += [run_job(S, st, name, "A0", ds, seed) for ds in ("unsw", "nsl") if ds in S.datasets for seed in S.seeds]
        for seed in S.seeds:
            J += [run_job(S, st, name, arm, ds, seed) for ds in S.datasets for arm in ("A3", "A5")]
    elif name == "ablation":
        arms = {"nsl": (["A2"] if S.include_a2 else []) + ["A1", "A4", "A6"], "unsw": list(S.ablation_unsw_arms)}
        for seed in (S.ablation_seeds or S.seeds):
            J += [run_job(S, st, name, arm, ds, seed) for ds in S.datasets for arm in arms[ds]]
    elif name == "shift":
        shifts = {"nsl": ("benign_holdout", "family_holdout"), "unsw": ("benign_holdout",)}   # S2 is NSL-only
        for ds in S.datasets:
            for seed in S.aux_seeds:
                J += [run_job(S, st, name, arm, ds, seed, shift=sh) for arm in S.shift_arms for sh in shifts[ds]]
    elif name == "operating":
        # operating-point sensitivity (run 5): the pre-registered stream rule chose target_fpr 0.005 (PROGRESS.md);
        # A5 at the next budgets of the same stream table is reported as a trade-off, never as the headline
        for ds in S.datasets:
            for seed in S.seeds:
                J += [run_job(S, st, name, "A5", ds, seed, tag=f"fpr{f}", extra=("--target_fpr", f))
                      for f in S.operating_fprs]
    elif name == "analyst":
        for ds in S.datasets:
            for seed in S.aux_seeds:
                J.append(run_job(S, st, name, "A4", ds, seed, shift="benign_holdout", tag="rb0.10",
                                 extra=("--review_budget", "0.10")))
    elif name == "deviations":
        for ds in S.datasets:
            for seed in S.dev_seeds:
                J.append(run_job(S, st, name, "A5", ds, seed, tag="m3", extra=("--buffer_mult", "3")))
                J.append(run_job(S, st, name, "A3", ds, seed, tag="t1", extra=("--calib", "single")))
    elif name == "g7":
        # SPEC §2 G7 side note: test file scaled with the TRAIN scaler; each run also scores the same final model on the
        # per-split test file (final.per_split_test), so the two scalings are compared on identical models.
        for ds in S.datasets:
            for seed in S.seeds:
                J += [run_job(S, st, name, arm, ds, seed, tag="trainfit", extra=("--scaler", "train_fit"))
                      for arm in ("A0", "A5")]
    elif name == "sweep":
        for ds in S.datasets:
            for seed in S.aux_seeds:
                for f in S.sweep_flips:
                    J.append(run_job(S, st, name, "A0", ds, seed, tag=f"flip{f}", extra=("--flip_percent", f)))
    else:
        raise ValueError(f"unknown phase {name}")
    return J


# ---------------------------------------------------------------------------------------------- phase decisions
def choose_unsw_epochs(S: Settings, st: dict, log=print) -> int:
    """G9: keep the initial-epoch setting whose A0 test acc/F1 is closest to the paper (89.19 / 90.14)."""
    sfx = f"_smoke{S.stream_limit}" if S.stream_limit else ""
    if S.unsw_epochs != "auto":
        _copy_untagged(S, int(S.unsw_epochs), sfx)
        return int(S.unsw_epochs)
    scores = {}
    for e in S.unsw_epoch_options:
        fs = [json.loads(p.read_text(encoding="utf-8"))["final"]
              for p in (_abs(S.out) / f"A0_unsw_{s}_e{e}{sfx}.json" for s in S.seeds) if p.exists()]
        if fs:
            acc, f1 = 100 * np.mean([f["acc"] for f in fs]), 100 * np.mean([f["f1"] for f in fs])
            scores[e] = {"n": len(fs), "acc": acc, "f1": f1,
                         "distance": abs(acc - PAPER["unsw"]["acc"]) + abs(f1 - PAPER["unsw"]["f1"])}
    if not scores:
        log("  UNSW epochs: no A0 UNSW runs yet -> 800 (README)")
        return 800
    best = min(scores, key=lambda e: (scores[e]["distance"], -e))
    _abs(S.out).mkdir(parents=True, exist_ok=True)
    (_abs(S.out) / "unsw_epochs.json").write_text(json.dumps({"chosen": best, "scores": scores}, indent=1),
                                                  encoding="utf-8")
    log(f"  UNSW epochs (G9): {best}  " + "  ".join(
        f"e{e}: acc {v['acc']:.2f} F1 {v['f1']:.2f} (n={v['n']})" for e, v in scores.items()))
    _copy_untagged(S, best, sfx)
    return best


def _copy_untagged(S: Settings, best: int, sfx: str) -> None:
    """The untagged A0 UNSW run IS the chosen tagged run (same config): copy it instead of re-running."""
    for s in S.seeds:
        src = _abs(S.out) / f"A0_unsw_{s}_e{best}{sfx}.json"
        dst = _abs(S.out) / f"A0_unsw_{s}{sfx}.json"
        if src.exists() and not dst.exists():
            r = json.loads(src.read_text(encoding="utf-8"))
            r["config"]["tag"] = ""
            r["config"]["copied_from"] = src.name
            dst.write_text(json.dumps(r, indent=1), encoding="utf-8")


def select_grid(S: Settings, st: dict, log=print) -> list:
    cmd = [sys.executable, "scripts/grid.py", "--select_only", "--out", f"{S.out}/grid",
           "--stream_limit", str(S.grid_limit), "--seeds", ",".join(map(str, S.grid_seeds))]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONUTF8": "1"})
    if r.returncode != 0:
        log("  grid selection failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        return []
    return load_grid_flags(S, log)


def load_grid_flags(S: Settings, log=print) -> list:
    p = _abs(S.out) / "grid" / "winner.json"
    if not p.exists():
        return []
    w = json.loads(p.read_text(encoding="utf-8"))
    log(f"  grid winner: {w['chosen']} ({'from grid' if w.get('from_grid') else 'no config beat A0 -> defaults'}, "
        f"{w.get('n_configs')} configs)")
    return list(w["flags"])


# ---------------------------------------------------------------------------------------------- crash safety
def write_snapshot(S: Settings, path) -> Path:
    """Atomically write results/ + ckpt/ + runner_state.json to `path` (a valid resume input, see the notebook)."""
    import zipfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    res = _abs(S.out)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, arc in ((res, "results"), (ROOT / "ckpt", "ckpt")):
            if base.is_dir():
                for f in sorted(base.rglob("*")):
                    if f.is_file() and not f.name.endswith(".tmp"):
                        zf.write(f, f"{arc}/{f.relative_to(base).as_posix()}")
        if (ROOT / STATE_FILE).exists():
            zf.write(ROOT / STATE_FILE, STATE_FILE)
    os.replace(tmp, path)
    return path


def push_snapshot(S: Settings, zip_path: Path, logdir: Path, msg: str):
    """Upload the snapshot as a new version of a private Kaggle Dataset (create it the first time). Non-blocking."""
    stage = zip_path.parent / "ueft_push"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(zip_path, stage / zip_path.name)         # upload a frozen copy, the snapshot keeps changing
    title = S.push_dataset.split("/")[-1]
    (stage / "dataset-metadata.json").write_text(json.dumps({"title": title, "id": S.push_dataset,
                                                             "licenses": [{"name": "other"}]}), encoding="utf-8")
    cmd = (f'kaggle datasets version -p "{stage}" -m "{msg}" -q 2>&1 || '
           f'kaggle datasets create -p "{stage}" -q 2>&1')
    fh = open(logdir / "push.log", "a", encoding="utf-8")
    fh.write(f"\n--- {time.strftime('%H:%M:%S')} {msg}\n")
    fh.flush()
    return subprocess.Popen(["bash", "-c", cmd], stdout=fh, stderr=subprocess.STDOUT)


# ---------------------------------------------------------------------------------------------- importing runs
def _copy_missing(src: Path, dst: Path) -> int:
    if dst.exists():
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return 1


def import_results(src: Path, root: Path | None = None, out: str = "results", datasets=("unsw",),
                   scaler: str = "train_fit", deploy_arms=None) -> dict:
    """Bring a snapshot / earlier output (a folder holding results/ and ckpt/) into this checkout.

    Same RUN_ID (a crash of this run): everything is restored. Earlier run: initial checkpoints, the unmodified-script
    runs, the G9 choice and the A0 runs are reused (none depends on the UEFT changes) - static-stream A0 runs only if
    they were scored with the same `scaler` (run 5 rescored A0 with train_fit); S1 shift A0 runs always (S1 is judged
    on the stream). The rest is kept under results/previous/<its run id>/ for the record, never mixed into tables.
    Run 6: any run of the same method version (run 5 onwards, i.e. scored with `scaler`) is reused, except the
    untagged static runs of `deploy_arms` that lack the deployment phase (they are rerun with --deploy).
    """
    deploy_arms = DEPLOY_ARMS if deploy_arms is None else tuple(deploy_arms)
    root = Path(root or ROOT)
    src = Path(src)
    sres, dres = src / "results", root / out
    rid_f = sres / "RUN_ID"
    rid = rid_f.read_text(encoding="utf-8").strip() if rid_f.exists() else "run2"
    n = {"ckpt": 0, "results": 0, "previous": 0, "run_id": rid}
    for f in (src / "ckpt").glob("*.pt"):
        n["ckpt"] += _copy_missing(f, root / "ckpt" / f.name)
    if not sres.is_dir():
        return n
    for f in sres.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(sres)
        if rid == RUN_ID:
            n["results"] += _copy_missing(f, dres / rel)
            continue
        if rel.parts[0] == PREVIOUS_DIR:
            continue
        n["previous"] += _copy_missing(f, dres / PREVIOUS_DIR / rid / rel)
        reuse = rel.name == "unsw_epochs.json" or (rel.parts[0] == "original" and any(f"_{d}" in rel.name for d in datasets))
        parts = rel.name[:-5].split("_")
        if len(rel.parts) == 1 and rel.suffix == ".json" and len(parts) >= 3 and parts[1] in datasets:
            c = _config_of(f)
            static_untagged = len(parts) == 3          # {arm}_{dataset}_{seed}.json
            if parts[0] == "A0" and "_holdout" in rel.name:
                reuse = True                            # S1 is judged on the stream
            elif c.get("scaler", "per_split") == scaler and c.get("input_tf", "none") == _preset_tf(parts[0]):
                reuse = not (static_untagged and parts[0] in deploy_arms and not c.get("deploy"))
        if reuse:
            n["results"] += _copy_missing(f, dres / rel)
    return n


def _preset_tf(arm: str) -> str:
    from ueft.config import PRESETS
    return PRESETS.get(arm, {}).get("input_tf", "none")


def _config_of(f: Path) -> dict:
    try:
        return json.loads(f.read_text(encoding="utf-8"))["config"]
    except Exception:
        return {"scaler": "?"}


# ---------------------------------------------------------------------------------------------- scheduler
class Runner:
    def __init__(self, S: Settings, log=print):
        self.S, self.log = S, log
        self.t0 = time.time()
        self.running: dict = {}           # slot -> (job, Popen, t_start, logfile)
        self.ready_keys: set = set()
        self.rate: dict = {}              # (kind, ds) -> [seconds per unit frac]
        self.stats = {"done": [], "failed": [], "skipped": 0, "deferred": [], "killed": []}
        self.logdir = _abs(S.out) / "logs_runner"
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.stopped = False
        self.retry: list = []
        self.last_snap = 0.0
        self.last_push = time.time()            # first upload after push_every_min (or at the end)
        self.push_proc = None

    def elapsed(self) -> float:
        return time.time() - self.t0

    @staticmethod
    def _rkey(j: Job) -> tuple:
        return (j.kind, j.ds, "full" if j.frac >= 0.5 else "reduced")

    def est(self, j: Job) -> float:
        r = self.rate.get(self._rkey(j))
        if r:
            return float(np.median(r)) * (1.0 if j.frac >= 0.5 else j.frac)
        full = self.rate.get((j.kind, j.ds, "full"))
        return (float(np.median(full)) if full else EST_SEC[j.ds]) * j.frac

    def _launch(self, j: Job, slot: int):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
               "OMP_NUM_THREADS": str(self.S.threads), "MKL_NUM_THREADS": str(self.S.threads),
               "OPENBLAS_NUM_THREADS": str(self.S.threads),
               "CUDA_VISIBLE_DEVICES": self.S.gpus[(slot if isinstance(slot, int) else len(self.running))
                                                   % len(self.S.gpus)] if self.S.gpus else ""}
        lp = self.logdir / f"{j.name}.log"
        fh = open(lp, "w", encoding="utf-8")
        p = subprocess.Popen(j.cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
        self.running[slot] = (j, p, time.time(), fh, lp)
        gpu = env["CUDA_VISIBLE_DEVICES"] or "cpu"
        self.log(f"[{self._clock()}] start  {j.name}  (worker {slot}, {gpu}, ~{self.est(j) / 60:.0f} min)")

    def _clock(self) -> str:
        s = int(self.elapsed())
        return f"{s // 3600:d}:{s % 3600 // 60:02d}"

    def _reap(self):
        for slot, (j, p, ts, fh, lp) in list(self.running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            dur = time.time() - ts
            del self.running[slot]
            ok = rc == 0 and (j.post(j, lp) if j.post else j.out.exists())
            if ok:
                self.rate.setdefault(self._rkey(j), []).append(dur if j.frac < 0.5 else dur / j.frac)
                if j.key:
                    self.ready_keys.add(j.key)
                self.stats["done"].append(j.name)
                self.log(f"[{self._clock()}] done   {j.name}  ({dur / 60:.1f} min)")
            elif j.attempts == 0 and not self.stopped:
                j.attempts += 1
                self.retry.append(j)
                self.log(f"[{self._clock()}] retry  {j.name} (exit {rc}; log {lp.name})")
            else:
                self.stats["failed"].append(j.name)
                tail = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                self.log(f"[{self._clock()}] FAILED {j.name} (exit {rc}, {dur / 60:.1f} min) — last lines of {lp.name}:\n    "
                         + "\n    ".join(tail))
            self.save_state()

    def _can_start(self, j: Job) -> bool:
        if j.key is None or j.key in self.ready_keys:
            return True
        return all(rj.key != j.key for rj, *_ in self.running.values())   # one job per new checkpoint

    def kill_all(self, why: str):
        for slot, (j, p, ts, fh, lp) in list(self.running.items()):
            p.kill()
            p.wait()
            fh.close()
            self.stats["killed"].append(j.name)
            self.log(f"[{self._clock()}] killed {j.name} ({why})")
        self.running.clear()

    def execute(self, jobs: list[Job]) -> None:
        """Run `jobs`; return when all of their blocking jobs finished (or the budget ran out)."""
        S = self.S
        pending = []
        for j in jobs:
            if j.out.exists():
                self.stats["skipped"] += 1
                if j.key:
                    self.ready_keys.add(j.key)
            else:
                if j.key and j.ckpt is not None and j.ckpt.exists():
                    self.ready_keys.add(j.key)          # initial model already cached (e.g. resumed ckpt/)
                pending.append(j)
        last_beat = time.time()
        while True:
            self._reap()
            pending += [j for j in self.retry if j in jobs]
            self.retry = [j for j in self.retry if j not in jobs]
            if self.elapsed() > S.hard_stop_h * 3600:
                self.kill_all("hard stop")
                self.stopped = True
            if self.stopped:
                self.stats["deferred"] += [j.name for j in pending]
                return
            for j in [j for j in pending if j.kind == "original"]:      # own slots: never hold a worker for hours
                if self.elapsed() + self.est(j) <= S.budget_h * 3600:
                    pending.remove(j)
                    self._launch(j, f"orig-{j.ds}")
            free = [s for s in range(S.n_parallel) if s not in self.running]
            for slot in free:
                fits = [j for j in pending if self._can_start(j)
                        and self.elapsed() + self.est(j) <= S.budget_h * 3600]
                if not fits:
                    break
                j = fits[0]
                pending.remove(j)
                self._launch(j, slot)
            ids = {id(x) for x in jobs}
            mine = [j for j, *_ in self.running.values() if j.blocking and id(j) in ids]
            if not mine and (not pending or not any(self.elapsed() + self.est(j) <= S.budget_h * 3600 for j in pending)):
                if pending:
                    self.log(f"[{self._clock()}] budget: {len(pending)} job(s) deferred to the next session: "
                             + ", ".join(j.name for j in pending))
                    self.stats["deferred"] += [j.name for j in pending]
                    if not self.running:
                        self.stopped = True
                return
            if time.time() - last_beat > 600:
                last_beat = time.time()
                self.log(f"[{self._clock()}] running: " + ", ".join(j.name for j, *_ in self.running.values())
                         + f" | pending in phase: {len(pending)}")
            time.sleep(3)

    def save_state(self, extra: dict | None = None):
        st = {"elapsed_h": self.elapsed() / 3600, "settings": {k: (list(v) if isinstance(v, tuple) else v)
                                                               for k, v in self.S.__dict__.items()},
              **{k: v for k, v in self.stats.items()},
              "sec_per_full_run": {f"{k[0]}:{k[1]}": float(np.median(v)) for k, v in self.rate.items() if k[2] == "full"},
              "sec_per_reduced_run": {f"{k[0]}:{k[1]}": float(np.median(v)) for k, v in self.rate.items() if k[2] == "reduced"}}
        if extra:
            st.update(extra)
        (ROOT / STATE_FILE).write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
        self.secure()

    def secure(self, force: bool = False):
        """Refresh the snapshot zip (≤ 1/min unless forced) and upload it every push_every_min (or when forced)."""
        S = self.S
        if not S.snapshot or (not force and time.time() - self.last_snap < 60):
            return
        try:
            zp = write_snapshot(S, S.snapshot)
            self.last_snap = time.time()
        except Exception as e:                                   # never let a backup problem stop the runs
            self.log(f"[{self._clock()}] snapshot failed: {e}")
            return
        due = force or time.time() - self.last_push >= S.push_every_min * 60
        if S.push_dataset and due and (self.push_proc is None or self.push_proc.poll() is not None):
            try:
                self.push_proc = push_snapshot(S, zp, self.logdir, f"{len(self.stats['done'])} runs done")
                self.last_push = time.time()
                self.log(f"[{self._clock()}] uploading snapshot to dataset {S.push_dataset} (log: push.log)")
            except Exception as e:
                self.log(f"[{self._clock()}] upload failed to start: {e}")

    def wait_push(self, timeout_s: float = 300):
        if self.push_proc is not None:
            try:
                rc = self.push_proc.wait(timeout=timeout_s)
                self.log(f"[{self._clock()}] snapshot upload {'finished' if rc == 0 else f'FAILED (exit {rc}, see push.log)'}")
            except subprocess.TimeoutExpired:
                self.log(f"[{self._clock()}] snapshot upload still running after {timeout_s / 60:.0f} min")


def run_all(S: Settings, log=print) -> dict:
    st = {"unsw_epochs": int(S.unsw_epochs) if S.unsw_epochs != "auto" else 800, "grid_flags": load_grid_flags(S, log)}
    p = _abs(S.out) / "unsw_epochs.json"
    if S.unsw_epochs == "auto" and p.exists():
        st["unsw_epochs"] = json.loads(p.read_text(encoding="utf-8"))["chosen"]
    (_abs(S.out)).mkdir(parents=True, exist_ok=True)
    (_abs(S.out) / "RUN_ID").write_text(RUN_ID, encoding="utf-8")
    R = Runner(S, log)
    log(f"runner: phases {S.phases}, seeds {S.seeds}, {S.n_parallel} workers x {S.threads} threads, "
        f"GPUs {S.gpus or 'none (CPU)'}, budget {S.budget_h} h (hard stop {S.hard_stop_h} h)")
    try:
        for ph in [p for p in ("baseline", "grid") if p in S.phases]:      # barriers: their result feeds later runs
            if R.stopped:
                break
            jobs = build_phase(ph, S, st)
            log(f"\n=== phase {ph}: {len(jobs)} jobs ===")
            R.execute(jobs)
            if ph == "baseline":
                st["unsw_epochs"] = choose_unsw_epochs(S, st, log)
            if ph == "grid" and not R.stopped:
                st["grid_flags"] = select_grid(S, st, log)
            R.save_state({"unsw_epochs": st["unsw_epochs"], "grid_flags": st["grid_flags"]})
        rest = [p for p in ALL_PHASES if p in S.phases and p not in ("baseline", "grid")]
        if rest and not R.stopped:
            jobs = [j for ph in rest for j in build_phase(ph, S, st)]       # one queue, priority = phase order
            # jobs that must train a new 800-epoch UNSW initial model (~55 min) go first, so they never form the tail
            jobs.sort(key=lambda j: 0 if (j.ds == "unsw" and j.ckpt is not None and not j.ckpt.exists()
                                          and not j.out.exists()) else 1)
            counts = {ph: sum(j.phase == ph for j in jobs) for ph in rest}
            log(f"\n=== phases {', '.join(f'{k} ({v})' for k, v in counts.items())}: {len(jobs)} jobs in one queue ===")
            R.execute(jobs)
            R.save_state({"unsw_epochs": st["unsw_epochs"], "grid_flags": st["grid_flags"]})
        if R.running:                                    # unmodified-script runs may still be going
            log("\nwaiting for: " + ", ".join(j.name for j, *_ in R.running.values()))
            while R.running:
                R._reap()
                if R.elapsed() > S.hard_stop_h * 3600:
                    R.kill_all("hard stop")
                    break
                time.sleep(3)
    finally:
        if R.running:
            R.kill_all("runner interrupted")
        R.save_state({"unsw_epochs": st["unsw_epochs"], "grid_flags": st["grid_flags"]})
        if S.snapshot:
            if R.push_proc is not None and R.push_proc.poll() is None:
                R.push_proc.kill()                              # superseded by the final upload
                R.push_proc.wait()
            R.secure(force=True)
            R.wait_push()
            R.log(f"snapshot: {S.snapshot}")
    s = R.stats
    log(f"\nrunner finished after {R.elapsed() / 3600:.2f} h: {len(s['done'])} done, {s['skipped']} already there, "
        f"{len(s['failed'])} failed, {len(s['deferred'])} deferred, {len(s['killed'])} killed")
    if s["deferred"] or s["killed"]:
        log("NOT COMPLETE: start a new session with the snapshot (or this notebook's output) as input and run again "
            "(finished runs are kept).")
    return s


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phases", default=",".join(DEFAULT_PHASES))
    ap.add_argument("--seeds", default="5009,5010,5011,5012,5013")
    ap.add_argument("--aux_seeds", default="5009,5010,5011")
    ap.add_argument("--dev_seeds", default="5009,5010")
    ap.add_argument("--no_original", action="store_true")
    ap.add_argument("--unsw_epochs", default="800")
    ap.add_argument("--unsw_epoch_options", default="800,300")
    ap.add_argument("--grid_limit", type=int, default=20_000)
    ap.add_argument("--grid_seeds", default="101,102")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--gpus", default="", help="e.g. '0,1'; empty = CPU")
    ap.add_argument("--budget_h", type=float, default=11.0)
    ap.add_argument("--hard_stop_h", type=float, default=11.5)
    ap.add_argument("--stream_limit", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--settings", default="", help="JSON file with Settings fields; replaces all other options")
    a = ap.parse_args(argv)
    pid = ROOT / PID_FILE
    pid.write_text(str(os.getpid()), encoding="utf-8")
    try:
        if a.settings:
            S = Settings(**json.loads(Path(a.settings).read_text(encoding="utf-8")))
            return 1 if run_all(S)["failed"] else 0
        return _main_args(a)
    finally:
        if pid.exists() and pid.read_text(encoding="utf-8").strip() == str(os.getpid()):
            pid.unlink()


def _main_args(a) -> int:
    S = Settings(seeds=[int(s) for s in a.seeds.split(",")], phases=a.phases.split(","),
                 aux_seeds=[int(s) for s in a.aux_seeds.split(",")], dev_seeds=[int(s) for s in a.dev_seeds.split(",")],
                 run_original={"nsl": not a.no_original, "unsw": not a.no_original},
                 unsw_epochs=a.unsw_epochs if a.unsw_epochs == "auto" else int(a.unsw_epochs),
                 unsw_epoch_options=tuple(int(e) for e in a.unsw_epoch_options.split(",")),
                 grid_limit=a.grid_limit, grid_seeds=tuple(int(s) for s in a.grid_seeds.split(",")),
                 n_parallel=a.parallel, threads=a.threads, gpus=[g for g in a.gpus.split(",") if g],
                 budget_h=a.budget_h, hard_stop_h=a.hard_stop_h, stream_limit=a.stream_limit, out=a.out)
    s = run_all(S)
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
