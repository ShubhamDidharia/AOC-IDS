"""Kaggle runner + report: original-script log parsing, phase job lists, scheduling rules (no real training)."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import kaggle_runner as kr  # noqa: E402

LOG = """seed =  5009 , first round: epoch =  0
Confusion matrix
[[ 7669  2042]
 [  436 12397]]
Accuracy  0.89
seed =  5010 , first round: epoch =  0
Confusion matrix
[[7000 2711]
 [ 900 11933]]
"""


def test_parse_original_log():
    rows = kr.parse_original_log(LOG)
    assert [r["seed"] for r in rows] == [5009, 5010]
    r = rows[0]
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (7669, 2042, 436, 12397)
    assert abs(r["fpr"] - 2042 / (2042 + 7669)) < 1e-12


def test_phase_jobs(tmp_path):
    S = kr.Settings(seeds=[5009, 5010], aux_seeds=[5009, 5010, 5011], out=str(tmp_path), unsw_epochs="auto",
                    run_original={"nsl": True, "unsw": False}, datasets=["nsl", "unsw"])
    st = {"unsw_epochs": 800, "grid_flags": ["--tau_acc=0.4"]}
    base = kr.build_phase("baseline", S, st)
    assert [j.name for j in base][:2] == ["original_nsl", "A0_nsl_5009"]
    assert {j.name for j in base} >= {"A0_unsw_5009_e800", "A0_unsw_5009_e300", "A0_unsw_5010_e300"}
    assert all(not j.blocking for j in base if j.kind == "original")
    grid = kr.build_phase("grid", S, st)
    assert len(grid) == 2 + 27 * 2 and all("--tau_acc=0.4" not in j.cmd for j in grid)      # grid ignores winner
    assert all(j.out.parent.name == "grid" and "_smoke20000" in j.name for j in grid)
    core = kr.build_phase("core", S, st)
    assert len(core) == 2 * 3 * 2 and all("--tau_acc=0.4" in j.cmd for j in core)           # winner applied
    assert [j.name for j in core[:2]] == ["A0_unsw_5009", "A0_unsw_5010"]                  # long jobs first
    unsw = next(j for j in core if j.ds == "unsw")
    assert unsw.cmd[unsw.cmd.index("--epochs") + 1] == "800" and "2784" in unsw.cmd
    dev = kr.build_phase("deviations", S, st)
    m3 = next(j for j in dev if j.name.endswith("_m3"))
    assert m3.cmd.index("--buffer_mult") > m3.cmd.index("--tau_acc=0.4")                    # explicit flag wins
    # S1 + S2 on NSL, S1 only on UNSW
    assert len(kr.build_phase("shift", S, st)) == 3 * 2 * 2 + 3 * 2          # default shift_arms: A3, A4


def test_default_plan_size():
    """The default Kaggle plan (run 6, UNSW only) stays around 3 h: guard against the job list silently growing.
    Run 6 = A0/A3/A5 and A1/A4 x 8 seeds. A0 reuses run 5's 800-epoch models; the UEFT arms read log1p inputs and
    share one 400-epoch initial model per seed (its own checkpoint, never the A0 one)."""
    S = kr.Settings()
    st = {"unsw_epochs": 800, "grid_flags": []}
    assert S.datasets == ["unsw"] and S.n_parallel == 4 and S.scaler == "train_fit"
    assert S.seeds == [5009, 5010, 5011, 5012, 5013, 5014, 5015, 5016]
    assert S.phases == ["core", "ablation"]
    jobs = [j for ph in S.phases for j in kr.build_phase(ph, S, st)]
    assert all(j.ds == "unsw" for j in jobs) and len({j.name for j in jobs}) == len(jobs)
    n = {ph: len(kr.build_phase(ph, S, st)) for ph in S.phases}
    assert n == {"core": 24, "ablation": 16}
    assert all(j.cmd[j.cmd.index("--scaler") + 1] == "train_fit" for j in jobs)
    ep = {j.name.split("_")[0]: j.cmd[j.cmd.index("--epochs") + 1] for j in jobs}
    assert ep == {"A0": "800", "A1": "400", "A3": "400", "A4": "400", "A5": "400"}
    a0 = {j.ckpt.name for j in jobs if j.name.startswith("A0")}
    ue = {j.ckpt.name for j in jobs if not j.name.startswith("A0")}
    assert all(c.startswith("unsw_") and "_e800" in c and "log1p" not in c for c in a0)
    assert all("_e400_log1p" in c for c in ue) and len(ue) == 8 and not (a0 & ue)
    # UEFT jobs of one seed share one checkpoint key, so they never train it twice at once
    assert len({j.key for j in jobs if not j.name.startswith("A0")}) == 8
    dep = {j.name for j in jobs if "--deploy" in j.cmd}
    assert dep == {f"{a}_unsw_{s}" for a in ("A0", "A3", "A5") for s in S.seeds}


def test_train_fit_scaler_keeps_training_data():
    """SPEC §2 G7: only the TEST file differs between the scalers, so the initial checkpoint is shared."""
    from ueft.data import load_dataset
    a, b = load_dataset("nsl", "per_split"), load_dataset("nsl", "train_fit")
    assert torch.equal(a.x_train, b.x_train) and not torch.equal(a.x_test, b.x_test)


def _dummy(name, key, sec, tmp_path, phase="core"):
    out = tmp_path / f"{name}.json"
    code = f"import time, pathlib; time.sleep({sec}); pathlib.Path(r'{out}').write_text('{{}}')"
    return kr.Job(name=name, phase=phase, cmd=[sys.executable, "-c", code], out=out, ds="nsl", key=key)


def test_scheduler_checkpoint_exclusive_and_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(kr.Runner, "save_state", lambda self, extra=None: None)
    S = kr.Settings(n_parallel=3, out=str(tmp_path), budget_h=1.0, hard_stop_h=2.0)
    R = kr.Runner(S, log=lambda *a: None)
    R.rate[("run", "nsl", "full")] = [1.0]                                     # 1 s per job
    jobs = [_dummy("a1", ("nsl", 1), 1.5, tmp_path), _dummy("a2", ("nsl", 1), 0.2, tmp_path),
            _dummy("b1", ("nsl", 2), 0.2, tmp_path)]
    starts = {}
    launch = R._launch
    monkeypatch.setattr(R, "_launch", lambda j, slot: (starts.__setitem__(j.name, time.time()), launch(j, slot)))
    t0 = time.time()
    R.execute(jobs)
    assert set(R.stats["done"]) == {"a1", "a2", "b1"}
    assert starts["a2"] >= starts["a1"] + 1.0                           # same new checkpoint: waits for a1
    assert starts["b1"] - t0 < 1.0                                      # other key: runs in parallel
    # budget: nothing starts that cannot finish in time; the phase is deferred
    R2 = kr.Runner(kr.Settings(n_parallel=2, out=str(tmp_path), budget_h=0.0005, hard_stop_h=1.0), log=lambda *a: None)
    R2.rate[("run", "nsl", "full")] = [60.0]
    R2.execute([_dummy("c1", None, 0.1, tmp_path)])
    assert R2.stats["deferred"] == ["c1"] and not R2.stats["done"] and R2.stopped


def test_snapshot_and_push_throttle(tmp_path, monkeypatch):
    """After finished runs the snapshot zip holds results/, ckpt/ and the state; uploads are throttled."""
    import zipfile
    out = tmp_path / "res"
    (out / "grid").mkdir(parents=True)
    (out / "A0_nsl_5009.json").write_text("{}")
    (out / "grid" / "A5_x.json").write_text("{}")
    S = kr.Settings(out=str(out), snapshot=str(tmp_path / "snap.zip"), push_dataset="me/ueft-results",
                    push_every_min=30)
    pushes = []
    monkeypatch.setattr(kr, "push_snapshot", lambda S, zp, logdir, msg: pushes.append(msg) or None)
    monkeypatch.setattr(kr, "ROOT", tmp_path)                    # state file + ckpt/ are read from ROOT
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "nsl_5009_e4.pt").write_bytes(b"x")
    R = kr.Runner(S, log=lambda *a: None)
    R.save_state()                                               # first save: snapshot written, no upload yet
    names = set(zipfile.ZipFile(S.snapshot).namelist())
    assert {"results/A0_nsl_5009.json", "results/grid/A5_x.json", "ckpt/nsl_5009_e4.pt", "runner_state.json"} <= names
    (out / "A3_nsl_5009.json").write_text("{}")
    R.save_state()                                               # < 60 s later: not rewritten
    assert "results/A3_nsl_5009.json" not in zipfile.ZipFile(S.snapshot).namelist() and not pushes
    R.secure(force=True)                                         # end of run: forced snapshot + upload
    assert "results/A3_nsl_5009.json" in zipfile.ZipFile(S.snapshot).namelist() and len(pushes) == 1


def test_settings_file_roundtrip(tmp_path):
    """The notebook passes Settings as JSON (lists for tuples); every field must survive."""
    import json
    S = kr.Settings(gpus=["0", "1"], snapshot="/x/s.zip", push_dataset="me/d")
    d = json.loads(json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in S.__dict__.items()}))
    S2 = kr.Settings(**d)
    assert S2.snapshot == "/x/s.zip" and list(S2.grid_seeds) == [101, 102] and S2.n_parallel == 4



def test_import_results(tmp_path):
    """An earlier run: checkpoints + A0 + G9 are reused, the rest goes to results/previous/<id>/ only.
    The same run id (a crash of this run): everything is restored."""
    src = tmp_path / "snap"
    (src / "results" / "grid").mkdir(parents=True)
    (src / "ckpt").mkdir()
    for f in ("A0_nsl_5009.json", "A0_unsw_5009.json", "A0_nsl_5009_flip0.json", "A3_nsl_5009.json",
              "unsw_epochs.json", "grid/winner.json"):
        (src / "results" / f).write_text('{"config": {"scaler": "train_fit", "deploy": true}}')
    (src / "results" / "A3_nsl_5009.json").write_text('{"config": {"scaler": "per_split"}}')   # older method version
    # run 6: same method version (train_fit) is reused, except deploy arms' static runs without the deploy phase
    L = '"input_tf": "log1p"'
    for f, c in (("A5_unsw_5011.json", '{"scaler": "train_fit", ' + L + '}'),
                 ("A5_unsw_5012.json", '{"scaler": "train_fit", "deploy": true, ' + L + '}'),
                 ("A1_unsw_5011.json", '{"scaler": "train_fit", ' + L + '}'),
                 ("A5_unsw_5011_fpr0.01.json", '{"scaler": "train_fit", ' + L + '}'),
                 ("A3_unsw_5011_benign_holdout.json", '{"scaler": "train_fit", ' + L + '}'),
                 ("A1_unsw_5012.json", '{"scaler": "per_split", ' + L + '}'),
                 ("A4_unsw_5012.json", '{"scaler": "train_fit"}')):        # run 5: original inputs -> not reused
        (src / "results" / f).write_text('{"config": ' + c + '}')
    # run 5: an A0 scored with the paper's test scaling only is NOT reused (rescored), its S1 run is
    (src / "results" / "A0_unsw_5010.json").write_text('{"config": {"scaler": "per_split"}}')
    (src / "results" / "A0_unsw_5010_benign_holdout.json").write_text('{"config": {"scaler": "per_split"}}')
    (src / "ckpt" / "unsw_5009_e800.pt").write_bytes(b"x")
    root = tmp_path / "repo"
    n = kr.import_results(src, root)
    res = root / "results"
    assert n["run_id"] == "run2" and n["ckpt"] == 1 and (root / "ckpt" / "unsw_5009_e800.pt").exists()
    assert (res / "A0_unsw_5009.json").exists()                          # default datasets: UNSW only
    assert not (res / "A0_unsw_5010.json").exists() and (res / "A0_unsw_5010_benign_holdout.json").exists()
    assert not (res / "A5_unsw_5011.json").exists() and (res / "A5_unsw_5012.json").exists()
    assert (res / "A1_unsw_5011.json").exists() and (res / "A5_unsw_5011_fpr0.01.json").exists()
    assert (res / "A3_unsw_5011_benign_holdout.json").exists() and not (res / "A1_unsw_5012.json").exists()
    assert not (res / "A4_unsw_5012.json").exists()
    assert not (res / "A0_nsl_5009.json").exists() and (res / "previous" / "run2" / "A0_nsl_5009.json").exists()
    kr.import_results(src, root, datasets=("nsl", "unsw"))
    assert (res / "A0_nsl_5009.json").exists() and (res / "A0_nsl_5009_flip0.json").exists()
    assert (res / "unsw_epochs.json").exists()
    assert not (res / "A3_nsl_5009.json").exists() and not (res / "grid").exists()
    assert (res / "previous" / "run2" / "A3_nsl_5009.json").exists()
    assert (res / "previous" / "run2" / "grid" / "winner.json").exists()
    # crash of this run: restore everything (but never re-import the previous/ copies of the previous run)
    (src / "results" / "RUN_ID").write_text(kr.RUN_ID)
    root2 = tmp_path / "repo2"
    kr.import_results(src, root2)
    assert (root2 / "results" / "A3_nsl_5009.json").exists() and (root2 / "results" / "grid" / "winner.json").exists()
