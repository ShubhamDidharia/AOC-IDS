# AOC-IDS
This is the code for the paper: ["AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection"](https://ieeexplore.ieee.org/document/10621346/) (Infocom 2024)  
Xinchen Zhang, Running Zhao, Zhihan Jiang, Zhicong Sun, Yulong Ding, Edith C.H. Ngai, Shuang-hua Yang.

## Dependencies
The project is implemented using PyTorch and has been tested on the following hardware and software configuration:

- Ubuntu 20.04 Desktop
- NVIDIA GeForce RTX 3090 GPUs
- CUDA, version = 11.7
- PyTorch, version = 1.13.1
- Anaconda3

### Installation
To install the necessary libraries and dependencies, run the following command:
```bash
pip install -r requirements.txt
```

## Experiments
We tested the effectiveness of our proposed method on the NSL-KDD and UNSW-NB15 datasets. Preprocessed versions of these datasets are provided in this repository, allowing for immediate execution. The continuous attributes have been normalized, and categorical attributes have been one-hot encoded.

Here is an example of how to start training:
```bash
python online_training.py --dataset unsw --epochs 800 --epoch_1 1 --flip_percent 0.05 --sample_interval 2784
```

## UEFT-IDS: trust-gated online adaptation (this fork)
Everything is run from `run.py`; `SPEC.md` is the design and `results/PROGRESS.md` the phase log.
`online_training.py` and `utils.py` are the untouched originals (regression reference).

One command per arm (NSL; for UNSW add `--dataset unsw --epochs 800 --flip_percent 0.05 --sample_interval 2784`):
```bash
python run.py --preset A0 --dataset nsl   # AOC-IDS reproduced (legacy head, RandomFlip on)
python run.py --preset A1 --dataset nsl   # + posterior decision head (K = 1 after the Phase 1 fallback)
python run.py --preset A2 --dataset nsl   # gate only, single centroid (same flags as A3 after the fallback)
python run.py --preset A3 --dataset nsl   # core method: evidence + calibration + fuzzy triage, flip off
python run.py --preset A4 --dataset nsl   # + drift monitor (PSI) + anchor tracking
python run.py --preset A5 --dataset nsl   # full UEFT-IDS: + bounded training reservoir
python run.py --preset A6 --dataset nsl   # stretch: + XAI agreement in the gate
```
Useful flags: `--seeds 5009-5013`, `--shift {benign_holdout,family_holdout}`, `--review_budget 0.10`
(analyst arm, uses stream labels), `--xai explain`, `--stream_limit N` (reduced dev run), `--skip_existing`.
Each run writes `results/{arm}_{dataset}_{seed}[_{shift}][_{tag}].json` (config, per-round log, final test metrics).

Full experiment (Phase 7) and tables/plots:
```bash
pytest -q                                 # CPU, < 2 min
bash scripts/run_arms.sh                  # all arms x {nsl, unsw} x 5 seeds + shift streams + analyst arm + flip sweep
python scripts/aggregate.py --plots results/plots   # -> results/tables/main.md, results/plots/plot1-6
```
`STAGES="arms shift"` etc. selects parts of `run_arms.sh`; finished runs are skipped, so it can be resumed.
The first stage, `grid` (`python scripts/grid.py`), is the §7.3 hyperparameter grid on tuning seeds 101/102, selected
on stream ground truth only; its winner (`results/grid/winner.json`) is applied to every later run.
On Kaggle: `kaggle/UEFT-IDS_kaggle.ipynb` runs all of it (resumable across sessions) and shows the original AOC-IDS
(paper, unmodified script, A0) next to UEFT-IDS (A3, A5); see `results/REPRO.md` § Kaggle.
Local reduced runs: `ARMS="A0 A3" bash scripts/run_dev.sh` (NSL, 3 seeds, 20k stream rows) — dev proxies only.

## Citation
If you find this code useful in your research, please cite:
```bibtex
@INPROCEEDINGS{zhang2024aoc,
  author={Zhang, Xinchen and Zhao, Running and Jiang, Zhihan and Sun, Zhicong and Ding, Yulong and Ngai, Edith C.H. and Yang, Shuang-Hua},
  booktitle={IEEE INFOCOM 2024 - IEEE Conference on Computer Communications}, 
  title={AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection}, 
  year={2024},
  volume={},
  number={},
  pages={581-590},
  keywords={Training;Decision making;Intrusion detection;Manuals;NSL-KDD;Feature extraction;Labeling;intrusion detection system;online learning;contrastive learning;Internet of Things},
  doi={10.1109/INFOCOM52122.2024.10621346}}
```


