"""Kaggle runner + report: original-script log parsing, phase job lists, scheduling rules (no real training)."""
import sys
import time
from pathlib import Path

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
                    run_original={"nsl": True, "unsw": False})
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
    assert len(kr.build_phase("shift", S, st)) == 3 * 3 * 2                                 # aux seeds, NSL only


def test_default_plan_size():
    """The default Kaggle plan (no baseline) stays ~4 h: guard against the job list silently growing back."""
    S = kr.Settings()
    st = {"unsw_epochs": 800, "grid_flags": []}
    assert "baseline" not in S.phases and S.n_parallel == 4
    n = {ph: len(kr.build_phase(ph, S, st)) for ph in S.phases}
    assert n == {"grid": 56, "core": 30, "ablation": 15, "shift": 18, "analyst": 3, "deviations": 8, "sweep": 9}
    assert sum(1 for ph in ("ablation", "shift", "analyst", "deviations", "sweep")
               for j in kr.build_phase(ph, S, st) if j.ds == "unsw") == 6                   # no new UNSW models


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
