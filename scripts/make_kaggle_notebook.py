"""Build kaggle/UEFT-IDS_kaggle.ipynb (the notebook that runs the final experiment on Kaggle).

  python scripts/make_kaggle_notebook.py

The notebook is thin: it gets the code, checks the GPU, resumes earlier sessions, calls scripts/kaggle_runner.py,
then scripts/aggregate.py + scripts/report.py, and shows the results. Edit the cells here, not in the .ipynb.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "UEFT-IDS_kaggle.ipynb"

CELLS: list[tuple[str, str]] = []


def md(s: str):
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str):
    CELLS.append(("code", s.strip("\n")))


md(r"""
# UEFT-IDS vs AOC-IDS — final runs on Kaggle

This notebook runs the whole final experiment of the project (SPEC §6 Phase 7) and shows the results side by side:

* **Original AOC-IDS:** the paper's numbers and our reproduction (arm **A0**, bit-exact with the unmodified `online_training.py` on CPU, see `tests/test_regression.py`).
* **UEFT-IDS (modified):** core method **A3**, full method **A5**, and the ablation arms A1, A4, A6.

**How to run it**
1. **Code:** push your commit to GitHub, then *Settings → Internet → On*. The notebook clones `GIT_URL` (branch `GIT_BRANCH`). It never reuses code from an attached earlier output. To use an uploaded `kaggle/ueft_ids_code.zip` dataset instead, set `CODE_SOURCE = "auto"`.
2. **Accelerator:** *Settings → Accelerator → GPU T4 x2*. Avoid P100: recent PyTorch builds on Kaggle no longer support it. If no GPU works, the notebook runs on CPU, which is slower but still works.
3. **Backup (strongly recommended for interactive runs):** *Add-ons → Secrets* → add `KAGGLE_USERNAME` and `KAGGLE_KEY` (from kaggle.com → Settings → API → Create New Token) and tick both for this notebook. The runner then uploads everything finished to a **private** dataset `<you>/ueft-results` every 20 min and at the end, so nothing is lost even if the session is reset.
4. **Run:** either *Run All* interactively or *Save Version → Save & Run All (Commit)*. The runs execute in a separate process: a kernel restart does not stop them. After a kernel restart, run cells 1–3 again and then cell 6, which re-attaches to the running process instead of starting a new one.
5. **Crash safety:** after every finished run, `/kaggle/working/ueft_resume.zip` is refreshed (results + saved models + state). To resume in a new session, add the `ueft-results` dataset (or that zip uploaded as a dataset, or this notebook's output) with *Add Input* and run again: finished runs are skipped.
6. **Results** are at the bottom: the headline table, the full tables, and the plots, all inside `ueft_results.zip`.

**Run 6 (this version): UNSW-NB15 only; log1p inputs for UEFT-IDS + a deployment protocol.** Run 5 showed every arm at test accuracy/F1 ≈ 90 with AUROC ≈ 97. Three changes:
1. **log1p inputs for the UEFT arms (A1–A6).** UNSW features are raw, heavy-tailed counts (e.g. `sbytes`: median 430, max 1.3·10⁷). MinMax scaling alone maps almost every flow to ≈ 0 on them. UEFT-IDS now applies log(1 + x) before the same MinMax scaling, with the same backbone, loss and optimiser, and the same test-scaling protocols. It was chosen on **stream labels only** (seed 5009, frozen initial model): stream AUROC 98.95 vs 98.74 at 400 epochs, and under the paper's per-file test scaling 98.93 vs 98.64, with stream FPR 1.05 % vs 1.49 % (`results/PROGRESS.md`). The UEFT initial model trains for 400 epochs (log1p at 400 already beats MinMax at 400), its own checkpoint per seed. **A0 is unchanged**: the paper's inputs and run 5's 800-epoch models, so the comparison is AOC-IDS as published vs UEFT-IDS as designed.
2. **Hybrid tree expert for the UEFT arms.** A LightGBM classifier on the inputs, fit once on X0 (~10 s), is fused with the contrastive probe's log-odds; the threshold is the same 0.5 % X0 false-positive budget, set on out-of-fold tree scores. The trust gate, calibration, online fine-tuning and deployment are unchanged. Stream labels only (A5, seed 5009): accuracy 87.54 → 89.21, F1 89.95 → 91.41, FPR 0.69 → 0.57 %, AUROC 98.97 → 99.16 over log1p alone.
3. **Protocol C (deployment).** After the two frozen scorings (A: paper scaling, B: train-fit scaling), A0, A3 and A5 keep running their own online loop on the paper-scaled test file: shuffled with a fixed seed, cut into stream-sized batches, each batch **predicted first and trained on afterwards**. Test labels are never used for training, gating or thresholds (`tests/test_deploy.py`); they only score the predictions.
**Required input:** run 5's output: the `ueft-results` dataset (it holds run 5), or run 5's `ueft_resume.zip` / `ueft_results.zip` uploaded as a dataset, added with *Add Input*. Cell 4 copies its 8 A0 initial models; everything else is rerun (run 5's results are kept under `results/previous/`). Without it, cell 4 stops (set `RECOMPUTE_MISSING = True` to retrain them instead, ~+2.5 h).
Rough cost: 40 runs on GPU T4 x2 with 4 workers: 8 new 400-epoch initial models (~22 min each) + A0/A3/A5 with deployment + A1/A4, **about 2.7 h of runs plus ~15 min of setup (≈ 2.9 h in total)**. Not in run 6, to stay near 3 h: S1, the operating points and A6 (their run-5 results, on the original inputs, stay under `results/previous/`). Nothing is cut off. If a session dies, add the `ueft-results` dataset again and Run All: finished runs are kept.
""")

md("## 1. Settings")
code(r"""
import os, sys, time, json, shutil, subprocess, glob, zipfile

GIT_URL       = "https://github.com/ShubhamDidharia/AOC-IDS.git"   # the code is cloned from here (CODE_SOURCE = "git")
GIT_BRANCH    = "main"
CODE_SOURCE   = "git"        # "git": always clone GIT_URL (needs Internet on); "auto": an uploaded code dataset if found, else git
SEEDS         = [5009, 5010, 5011, 5012, 5013, 5014, 5015, 5016]    # reporting seeds (SPEC §7.4): A0, A3, A5
ABLATION_SEEDS = SEEDS                                               # A1, A4, A6
AUX_SEEDS     = [5009, 5010, 5011]          # shift streams (S1)
DEV_SEEDS     = [5009, 5010]                # spec settings next to the recorded deviations
DATASETS      = ["unsw"]     # UNSW-NB15 only (user decision 2026-12-07); ["nsl", "unsw"] brings NSL-KDD back
PHASES        = ["core", "ablation"]   # run 6; "shift", "operating", "analyst", "deviations", "g7", "grid", "sweep", "baseline" exist
RECOMPUTE_MISSING = False  # True: run even if run 5's models are not attached (retrains them, ~+2.5 h)
RUN_ORIGINAL  = {"nsl": True, "unsw": True}   # only used by the optional "baseline" phase
UNSW_EPOCHS   = 800        # SPEC §2 G9, decided on Kaggle 2026-12-06 (results/unsw_epochs.json); "auto" redoes it
GRID_LIMIT    = 20_000     # stream rows per §7.3 grid run (0 = full stream, ~5x more grid time)
INCLUDE_A2    = False      # A2 has the same flags as A3 after the Phase 1 K = 1 fallback (identical runs)
SHIFT_ARMS    = ["A3", "A4"]   # S1 runs (A0, A3, A4) are reused from run 5 (S1 is judged on the stream)
TEST_SCALER   = "train_fit"    # every run also scores the paper's per-file test scaling (final.per_split_test)
DEPLOY        = True           # run 6: static A0/A3/A5 runs add protocol C (test-then-train on the paper-scaled test file)
UEFT_EPOCHS   = 400            # run 6: initial epochs of the UEFT arms (log1p inputs, own checkpoint); A0 keeps UNSW_EPOCHS
N_PARALLEL    = max(1, min(4, os.cpu_count() or 2))   # worker processes (Kaggle GPU sessions have 4 vCPUs)
THREADS       = 1          # BLAS/OpenMP threads per worker
BUDGET_HOURS  = 11.0       # safety net for Kaggle's 12 h limit only; the run-6 plan finishes by itself in ~2.9 h
HARD_STOP_H   = 11.5
RUN_TESTS     = True       # pytest -q (about 1-2 min) before the runs
PUSH_DATASET  = "auto"     # "auto" = <your username>/ueft-results if the Kaggle API secrets are set; "" = no upload
PUSH_EVERY_MIN = 20
STREAM_LIMIT  = 0          # 0 = full streams (the real experiment). >0 only to test this notebook quickly.

ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK = "/kaggle/working" if ON_KAGGLE else os.environ.get("UEFT_WORK", os.path.abspath("ueft_work"))
if os.environ.get("UEFT_LOCAL_TEST"):        # used only to test this notebook off Kaggle
    SEEDS, AUX_SEEDS, DEV_SEEDS, STREAM_LIMIT, GRID_LIMIT = [5009], [5009], [5009], 5568, 2000
    ABLATION_SEEDS = [5009]
    RUN_ORIGINAL, RUN_TESTS, N_PARALLEL, UNSW_EPOCHS, UEFT_EPOCHS = {"nsl": False, "unsw": False}, False, 1, 2, 1
    UNSW_EPOCH_OPTIONS = (2, 1)
else:
    UNSW_EPOCH_OPTIONS = (800, 300)
REPO = os.path.join(WORK, "AOC-IDS")
SNAPSHOT = os.path.join(WORK, "ueft_resume.zip")   # refreshed after every finished run
os.makedirs(WORK, exist_ok=True)
_t0 = os.path.join(WORK, ".nb_t0")                 # the time budget counts from the FIRST run of this cell
if not os.path.exists(_t0):
    open(_t0, "w").write(str(time.time()))
NB_T0 = float(open(_t0).read())
print("working dir:", WORK, "| Kaggle:", ON_KAGGLE, f"| session clock: {(time.time() - NB_T0) / 3600:.2f} h")
""")

md("## 2. Get the code (uploaded dataset → else git clone)")
code(r"""
def find_uploaded_code():
    if os.environ.get("UEFT_REPO"):
        return os.environ["UEFT_REPO"]
    if CODE_SOURCE == "git":
        return None          # never pick up old code from an attached earlier output
    found = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/run.py", recursive=True)
             if os.path.exists(os.path.join(os.path.dirname(p), "ueft", "loop.py"))]
    fresh = [r for r in found if not os.path.exists(os.path.join(r, "runner_state.json"))]
    return (fresh or found or [None])[0]      # prefer the uploaded code dataset; else an earlier session's output

IGNORE = shutil.ignore_patterns(".git", "ckpt", "__pycache__", ".pytest_cache", "results", "kaggle", "ueft_work")
if os.path.exists(os.path.join(REPO, "run.py")):
    print("code already in place:", REPO)
else:
    src = find_uploaded_code()
    if src:
        print("copying code from", src)
        shutil.copytree(src, REPO, ignore=IGNORE, dirs_exist_ok=True)
    else:
        print("no uploaded code dataset found -> git clone", GIT_URL)
        subprocess.run(["git", "clone", "--depth", "1", "-b", GIT_BRANCH, GIT_URL, REPO], check=True)
os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
os.chdir(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]
assert os.path.exists("NSL_pre_data/PKDDTrain+.csv") and os.path.exists("UNSW_pre_data/UNSWTrain.csv"), "data files missing"
print("repo:", os.getcwd())
print("commit:", subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip()
      if os.path.isdir(".git") else "(uploaded bundle, no git history)")
""")

md("## 3. Environment and GPU check")
code(r"""
import importlib
missing = [m for m in ("numpy", "pandas", "sklearn", "scipy", "lightgbm", "matplotlib", "pytest")
           if importlib.util.find_spec(m) is None]
if missing:
    pipnames = {"sklearn": "scikit-learn"}
    print("installing", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + [pipnames.get(m, m) for m in missing], check=True)

import torch, numpy, sklearn, scipy, lightgbm
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | numpy {numpy.__version__} | "
      f"sklearn {sklearn.__version__} | scipy {scipy.__version__} | lightgbm {lightgbm.__version__}")
GPUS = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        try:
            x = torch.randn(256, 256, device=f"cuda:{i}")
            float((x @ x).sum())                       # fails here if this PyTorch build has no kernels for the GPU
            GPUS.append(str(i))
            print(f"GPU {i}: {torch.cuda.get_device_name(i)} OK")
        except Exception as e:
            print(f"GPU {i}: {torch.cuda.get_device_name(i)} NOT usable ({str(e).splitlines()[0]})")
if not GPUS:
    print("WARNING: no usable GPU -> running on CPU. On Kaggle choose Accelerator 'GPU T4 x2'.")
print("CPUs:", os.cpu_count(), "| workers:", N_PARALLEL, "| GPUs used:", GPUS or "none")
""")

md("## 3b. Off-machine backup (Kaggle API secrets)")
code(r"""
PUSH = ""
if PUSH_DATASET and ON_KAGGLE:
    try:
        from kaggle_secrets import UserSecretsClient
        sec = UserSecretsClient()
        os.environ["KAGGLE_USERNAME"] = sec.get_secret("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = sec.get_secret("KAGGLE_KEY")
        PUSH = PUSH_DATASET if PUSH_DATASET != "auto" else f"{os.environ['KAGGLE_USERNAME']}/ueft-results"
        r = subprocess.run(["kaggle", "datasets", "list", "--mine", "-s", "ueft-results"], capture_output=True, text=True)
        if r.returncode != 0:
            print("Kaggle API check failed -> no upload:", (r.stdout + r.stderr)[-500:])
            PUSH = ""
    except Exception as e:
        print("no Kaggle API secrets -> no off-machine upload (", type(e).__name__, ")")
print("backup:", f"private dataset {PUSH}, every {PUSH_EVERY_MIN} min + at the end" if PUSH else "local zip only",
      "| local zip:", SNAPSHOT)
""")

md("## 4. Resume: bring in results from an earlier session (dataset, uploaded zip, or earlier output added as input)")
code(r"""
def _extract_zips():
    # snapshot zips (ueft_resume.zip / ueft_results.zip) attached as input, or left in WORK by this session
    dirs = []
    zips = glob.glob("/kaggle/input/**/*.zip", recursive=True) + ([SNAPSHOT] if os.path.exists(SNAPSHOT) else [])
    for i, z in enumerate(zips):
        try:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
                if not any(n.endswith("runner_state.json") for n in names) or not any(n.startswith("results/") for n in names):
                    continue
                d = os.path.join(WORK, "_resume", str(i))
                zf.extractall(d)
                dirs.append(d)
                print("snapshot zip:", z)
        except zipfile.BadZipFile:
            print("skipping damaged zip:", z)
    return dirs

def resume_from_inputs():
    # same run id (a snapshot of this run) -> restore everything; an older run -> its models, S1 A0 runs, G9 only
    import kaggle_runner as kr
    n = 0
    states = glob.glob("/kaggle/input/**/runner_state.json", recursive=True)
    states += [s for d in _extract_zips() for s in glob.glob(os.path.join(d, "**", "runner_state.json"), recursive=True)]
    for state in states:
        prev = os.path.dirname(state)
        if os.path.basename(prev) == "results" and not os.path.isdir(os.path.join(prev, "results")):
            prev = os.path.dirname(prev)          # ueft_results.zip layout: results/runner_state.json
        got = kr.import_results(prev, REPO, datasets=tuple(DATASETS))
        n += got["ckpt"] + got["results"]
        print(f"imported from {prev} ({got['run_id']}): {got['ckpt']} models, {got['results']} result files reused, "
              f"{got['previous']} kept for the record under results/{kr.PREVIOUS_DIR}/")
    return n

print("files copied from earlier sessions:", resume_from_inputs() if ON_KAGGLE or os.path.exists(SNAPSHOT) else 0)
print("result files present:", len(glob.glob("results/*.json")), "| checkpoints:", len(glob.glob("ckpt/*.pt")))
if not STREAM_LIMIT:
    need = [f"ckpt/unsw_{s}_e{UNSW_EPOCHS}.pt" for s in SEEDS if "unsw" in DATASETS]
    if "shift" in PHASES:
        need += [f"ckpt/unsw_{s}_e{UNSW_EPOCHS}_benign_holdout.pt" for s in AUX_SEEDS] +                 [f"results/A0_unsw_{s}_benign_holdout.json" for s in AUX_SEEDS]
    missing = [f for f in need if not os.path.exists(f)]
    if missing and not RECOMPUTE_MISSING:
        raise RuntimeError(f"run 6 needs run 5's initial models as input (Add Input -> the ueft-results dataset or "
                           f"run 5's ueft_resume.zip / ueft_results.zip uploaded as a dataset). Missing {len(missing)} "
                           f"files, e.g. {missing[:3]}. Or set RECOMPUTE_MISSING = True in cell 1 (~+2.5 h).")
    print(f"run-5 inputs found: {len(SEEDS)} A0 initial models" if not missing else
          f"RECOMPUTE_MISSING: {len(missing)} inputs missing, they are recomputed")
""")

md("## 5. Sanity tests (CPU, about 1–2 min)")
code(r"""
if RUN_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "-p", "no:cacheprovider"],
                       capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    print(r.stdout[-3000:], r.stderr[-2000:])
    print("TESTS PASSED" if r.returncode == 0 else "TESTS FAILED: read the output above before trusting the runs")
""")

md(r"""
## 6. Run the experiment

Phases (each run = one seed; finished runs are skipped). All phases run on `DATASETS` (UNSW only). Every run scores the test file twice with the same final model: scaled with the training-file scaler (`TEST_SCALER`) and scaled on its own as in the paper's code (`final.per_split_test`). With `DEPLOY`, static A0/A3/A5 runs then continue online on the paper-scaled test file (`final.deploy`, protocol C).

| phase | what |
|---|---|
| core | A0, A3, A5, `SEEDS` (the headline numbers), each with the deployment phase (protocol C). A3 trains each seed's log1p initial model |
| ablation | A1, A4, `ABLATION_SEEDS` (log1p inputs, frozen protocols only) |
| shift | S1 benign-mode holdout (service `dns` normals held out of X0, injected in the stream's 2nd half) for A3, A4, `AUX_SEEDS`; reused from run 5 (S1 A0 from run 4) |
| operating | A5 at X0 false-positive budgets 1 % and 2 % (tags `fpr0.01`, `fpr0.02`), `SEEDS`, reused from run 5: the operating-point trade-off. The headline stays at 0.5 %, chosen by the pre-registered stream rule |

Not in the run-6 plan (earlier results are kept under `results/previous/`): S1, the operating points, A6, the analyst arm, the deviation checks, the §7.3 grid and the A0 RandomFlip sweep. Everything is one queue in the order above; runs that train a new initial model start first.

The runner is a separate process (log: `/kaggle/working/runner.log`). This cell starts it, or re-attaches if it is already running, and prints its progress live: one line per run that starts or finishes, plus a heartbeat every 10 minutes. Stopping this cell does **not** stop the runs; run the cell again to watch. Per-run logs: `results/logs_runner/`.
""")
code(r"""
import kaggle_runner as kr
LOG = os.path.join(WORK, "runner.log")

def _alive(pid):
    if "proc" in globals() and proc.pid == pid:
        return proc.poll() is None                   # started from this kernel: also reaps it when it ends
    if os.name == "nt":                              # (local tests only; os.kill(pid, 0) would kill it on Windows)
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    try:
        return open(f"/proc/{pid}/stat").read().split(") ")[1][0] not in "ZX"   # a zombie has finished
    except Exception:
        return False

def runner_pid():
    try:
        pid = int(open(os.path.join(REPO, kr.PID_FILE)).read())
    except Exception:
        return None
    return pid if _alive(pid) else None

pid = runner_pid()
if pid:
    print(f"runner already running (pid {pid}) -> attaching")
else:
    settings = dict(seeds=SEEDS, aux_seeds=AUX_SEEDS, dev_seeds=DEV_SEEDS, phases=PHASES, run_original=RUN_ORIGINAL,
                    datasets=DATASETS, ablation_seeds=ABLATION_SEEDS, scaler=TEST_SCALER, deploy=DEPLOY, ueft_epochs=UEFT_EPOCHS,
                    unsw_epochs=UNSW_EPOCHS, unsw_epoch_options=list(UNSW_EPOCH_OPTIONS), grid_limit=GRID_LIMIT,
                    include_a2=INCLUDE_A2, shift_arms=list(SHIFT_ARMS), n_parallel=N_PARALLEL, threads=THREADS,
                    gpus=GPUS, budget_h=BUDGET_HOURS - (time.time() - NB_T0) / 3600,
                    hard_stop_h=HARD_STOP_H - (time.time() - NB_T0) / 3600, stream_limit=STREAM_LIMIT,
                    snapshot=SNAPSHOT, push_dataset=PUSH, push_every_min=PUSH_EVERY_MIN)
    json.dump(settings, open("runner_settings.json", "w"), indent=1)
    with open(LOG, "a") as fh:
        proc = subprocess.Popen([sys.executable, "-u", "scripts/kaggle_runner.py", "--settings", "runner_settings.json"],
                                cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, "PYTHONUTF8": "1"})
    for _ in range(20):                              # wait for the pid file
        if runner_pid():
            break
        time.sleep(0.5)
    print(f"runner started (pid {proc.pid}), log {LOG}")

pos = 0
try:
    while True:
        if os.path.exists(LOG):
            with open(LOG, encoding="utf-8", errors="replace") as fh:
                fh.seek(pos)
                new = fh.read()
                pos = fh.tell()
            if new:
                print(new, end="", flush=True)
        if not runner_pid():
            break
        time.sleep(15)
    print("\nrunner process finished")
except KeyboardInterrupt:
    print("\nstopped watching - the runs continue in the background. Run this cell again to re-attach.")
""")

md("## 7. Build the tables and plots")
code(r"""
SMOKE = [f"--smoke", f"_smoke{STREAM_LIMIT}"] if STREAM_LIMIT else []
cmds = [[sys.executable, "scripts/aggregate.py", "--plots", "results/plots"] + SMOKE,
        [sys.executable, "scripts/report.py"] + SMOKE]
for cmd in cmds:
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
    print(r.stdout[-1500:], r.stderr[-3000:])
""")

md(r"""
## 8. Results: original AOC-IDS vs UEFT-IDS

The table to quote. **AOC-IDS paper** = reported numbers. **AOC-IDS original code** = the unmodified script run in this session. **A0** = our reproduction of it. **A3 / A5** = UEFT-IDS core / full. Δ and p are paired over seeds.
""")
code(r"""
from IPython.display import Markdown, Image, display, FileLink
display(Markdown(open("results/tables/headline.md", encoding="utf-8").read()))
""")

md("## 9. Full tables: ablation A0–A6, paired tests, §9 success criteria, shift streams, deviations, grid")
code(r"""
display(Markdown(open("results/tables/main.md", encoding="utf-8").read()))
if os.path.exists("results/tables/grid.md"):
    display(Markdown(open("results/tables/grid.md", encoding="utf-8").read()))

""")

md("## 10. Plots (SPEC §8)")
code(r"""
captions = {
    "plot1_pl_precision.png": "1. Pseudo-label precision per round. Solid = all predictions, dashed = Accept tier (what UEFT-IDS trains on).",
    "plot2_fpr_by_arm.png": "2. Test false-positive rate by arm (mean ± SD), with the paper's FPR and the SPEC target.",
    "plot3_abstention_vs_fpr.png": "3. Abstention (Quarantine + Review) vs FPR reduction relative to A0, per seed.",
    "plot4_reliability.png": "4. Reliability diagram, A0 vs A3 (test set).",
    "plot5_s1_mode_fpr_drift.png": "5. S1: FPR on the injected benign mode per round, and the drift signals.",
    "plot6_seconds_per_round.png": "6. Seconds per round: A4 (unbounded pool) vs A5 (bounded reservoir).",
}
for f, cap in captions.items():
    p = os.path.join("results/plots", f)
    if os.path.exists(p):
        display(Markdown(f"**{cap}**"))
        display(Image(filename=p))
    else:
        print("missing (not enough runs yet):", f)
""")

md("## 11. Run status and download")
code(r"""
if runner_pid():
    print("WARNING: the runner is still running - these results are partial. Re-run cell 6 to wait for it.")
st = json.load(open("runner_state.json", encoding="utf-8"))
print(f"this session: {len(st['done'])} runs done, {st['skipped']} already there, {len(st['failed'])} failed, "
      f"{len(st['deferred'])} deferred, {len(st['killed'])} killed")
print("measured minutes per full-stream run:", {k: round(v / 60, 1) for k, v in st.get("sec_per_full_run", {}).items()})
if st["failed"]:
    print("FAILED (see results/logs_runner/<name>.log):", st["failed"])
if st["deferred"] or st["killed"] or st["failed"]:
    print("\nNOT COMPLETE -> start a new session with the ueft-results dataset (or ueft_resume.zip / this notebook's"
          " output) added as input; finished runs are kept, failed ones are tried again. Read the failed logs first.")
else:
    print("\nCOMPLETE: every requested run has a result file.")
archive = str(kr.write_snapshot(kr.Settings(), os.path.join(WORK, "ueft_results.zip")))   # also a valid resume input
print("results archive:", archive, f"({os.path.getsize(archive) / 1e6:.1f} MB)")
display(FileLink(os.path.relpath(archive, os.getcwd())))
""")


def build() -> dict:
    cells = []
    for i, (kind, src) in enumerate(CELLS):
        lines = src.splitlines(keepends=True)
        c = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        cells.append(c)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                    "isGpuEnabled": True, "language": "python", "sourceType": "notebook"}}}


def main():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
