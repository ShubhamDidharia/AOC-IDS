"""Data loading and splitting, identical to online_training.py / utils.SplitData (SPEC §2 G1, G7)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "nsl": ("NSL_pre_data/PKDDTrain+.csv", "NSL_pre_data/PKDDTest+.csv"),
    "unsw": ("UNSW_pre_data/UNSWTrain.csv", "UNSW_pre_data/UNSWTest.csv"),
}


@dataclass
class Dataset:
    x_train: torch.Tensor          # float32, scaled
    y_train: torch.Tensor          # long, 1 = attack
    x_test: torch.Tensor
    y_test: torch.Tensor
    test_family: np.ndarray | None  # NSL labels5 of the test file (per-family recall only)
    feature_names: list[str]
    train_family: np.ndarray | None = None  # NSL labels5 of the train file (shift streams only, §7.2)


def _split_xy(df: pd.DataFrame, dataset: str):
    """Same label/feature extraction as utils.SplitData.transform."""
    if dataset == "nsl":
        y = df["labels2"]
        X_ = df.drop(["labels5", "labels2"], axis=1)
        y = (y != "normal")
        y_ = np.asarray(y).astype("float32")
    elif dataset == "unsw":
        y_ = df["label"].to_numpy(dtype=np.int64)
        X_ = df.drop("label", axis=1)
    else:
        raise ValueError("--dataset must be either 'nsl' or 'unsw'")
    return X_, y_


def load_dataset(dataset: str, scaler: str = "per_split", root: Path = ROOT, input_tf: str = "none") -> Dataset:
    """Load train/test CSVs.

    input_tf='log1p' (DEVIATION, run 6): log(1 + x) on every raw feature BEFORE the MinMaxScaler. UNSW features are
    raw, heavy-tailed counts (e.g. sbytes: median 430, max 1.3e7), so MinMax alone squeezes almost every flow to ~0
    on them. All features are >= 0; one-hot columns map to {0, ln 2} and MinMax turns them back into {0, 1}.
    The scaler protocol (per_split / train_fit) is applied unchanged after the transform.

    scaler='per_split' reproduces the original quirk (a MinMaxScaler fit on each file, SPEC §2 G7).
    scaler='train_fit' fits on the train file and applies it to the test file (side note only).
    """
    train_path, test_path = (Path(root) / p for p in FILES[dataset])
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    Xtr, ytr = _split_xy(train_df, dataset)
    Xte, yte = _split_xy(test_df, dataset)
    if input_tf == "log1p":
        if (Xtr.to_numpy() < 0).any() or (Xte.to_numpy() < 0).any():
            raise ValueError("--input_tf log1p needs non-negative features")
        Xtr = pd.DataFrame(np.log1p(Xtr.to_numpy(np.float32)), columns=Xtr.columns, copy=False)   # float32: memory
        Xte = pd.DataFrame(np.log1p(Xte.to_numpy(np.float32)), columns=Xte.columns, copy=False)
    elif input_tf != "none":
        raise ValueError(f"unknown input_tf {input_tf}")
    if scaler == "per_split":
        xtr = MinMaxScaler().fit(Xtr).transform(Xtr)
        xte = MinMaxScaler().fit(Xte).transform(Xte)
    elif scaler == "train_fit":
        sc = MinMaxScaler().fit(Xtr)
        xtr = sc.transform(Xtr)
        xte = sc.transform(Xte)  # not clipped: test values may fall outside [0, 1]
    else:
        raise ValueError(f"unknown scaler {scaler}")

    fam = test_df["labels5"].to_numpy() if dataset == "nsl" else None
    tr_fam = train_df["labels5"].to_numpy() if dataset == "nsl" else None
    return Dataset(
        train_family=tr_fam,
        x_train=torch.from_numpy(xtr.astype(np.float32)),
        y_train=torch.from_numpy(ytr).long(),
        x_test=torch.from_numpy(xte.astype(np.float32)),
        y_test=torch.from_numpy(yte).long(),
        test_family=fam,
        feature_names=list(Xtr.columns),
    )


def split_labelled_stream(x, y, percent: float, seed: int, stream_limit: int | None = None):
    """X0 (labelled 1-percent) and the unlabelled stream (percent), exactly as the original (G1).

    stream_limit truncates the stream AFTER the split (no RNG use), for smoke runs / tests.
    """
    x0, xs, y0, ys = train_test_split(x, y, test_size=percent, random_state=seed)
    if stream_limit:
        xs, ys = xs[:stream_limit], ys[:stream_limit]
    return x0, xs, y0, ys

def split_indices(n: int, percent: float, seed: int, stream_limit: int | None = None):
    """Row indices of X0 and of the stream, identical to split_labelled_stream's split
    (ShuffleSplit permutations depend only on n and random_state)."""
    i0, i_s = train_test_split(np.arange(n), test_size=percent, random_state=seed)
    if stream_limit:
        i_s = i_s[:stream_limit]
    return i0, i_s


# --- shift streams (SPEC §7.2). Built from the TRAINING file only; the test set is untouched. ---
SHIFT_SERVICE = {"nsl": "service_domain_u", "unsw": "service_dns"}
SHIFT_FAMILY = "R2L"
SHIFT_RNG_OFFSET = 202      # documented offset: interleaving of injected rows in the second half


def mode_mask(x: torch.Tensor, y: torch.Tensor, feature_names: list[str], dataset: str) -> np.ndarray:
    """S1 benign mode: normals whose one-hot service column is set."""
    j = feature_names.index(SHIFT_SERVICE[dataset])
    return (x[:, j].numpy() > 0.5) & (y.numpy() == 0)


def _second_half_injection(n_rest: int, held: np.ndarray, rest: np.ndarray, seed: int) -> np.ndarray:
    """Order = first half of `rest` (unchanged), then the second half of `rest` shuffled with `held`."""
    half = (n_rest + len(held)) // 2
    first, second = rest[:half], np.concatenate([rest[half:], held])
    rng = np.random.default_rng(seed + SHIFT_RNG_OFFSET)
    return np.concatenate([first, second[rng.permutation(len(second))]])


def build_shift(kind: str, data: "Dataset", dataset: str, x0, y0, xs, ys, i0, i_s, seed: int):
    """Apply a shift to (X0, stream). Returns x0, y0, xs, ys, tag (bool per stream row: injected rows).

    S1 benign_holdout: drop the mode normals from X0; mode rows of the stream appear only in its
                       second half. tag = mode rows (their FPR is the per-round metric).
    S2 family_holdout (NSL): drop R2L from X0; R2L rows of the stream appear only in its second half.
                       tag = R2L rows (their recall is the per-round metric).
    """
    if kind == "benign_holdout":
        m0 = mode_mask(x0, y0, data.feature_names, dataset)
        ms = mode_mask(xs, ys, data.feature_names, dataset)
    elif kind == "family_holdout":
        if data.train_family is None:
            raise SystemExit("family_holdout needs NSL labels5")
        m0 = data.train_family[i0] == SHIFT_FAMILY
        ms = data.train_family[i_s] == SHIFT_FAMILY
    else:
        raise ValueError(kind)
    keep0 = torch.as_tensor(~m0)
    x0, y0 = x0[keep0], y0[keep0]
    held, rest = np.flatnonzero(ms), np.flatnonzero(~ms)
    order = _second_half_injection(len(rest), held, rest, seed)
    tag = ms[order]
    order_t = torch.as_tensor(order)
    return x0, y0, xs[order_t], ys[order_t], tag
