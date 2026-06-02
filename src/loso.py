from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def _is_augmented_sources(src: np.ndarray) -> np.ndarray:
    return np.array(["_aug_" in str(s) for s in src], dtype=bool)


def loso_masks_for_skier(
    skier_id,
    full_seq_skier: np.ndarray,
    full_seq_src: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_aug_all = _is_augmented_sources(full_seq_src)
    test_mask = (full_seq_skier == skier_id) & (~is_aug_all)
    train_val_mask = full_seq_skier != skier_id
    return test_mask, train_val_mask, is_aug_all


def split_train_val_by_base_source(
    train_val_src: np.ndarray,
    skier_id,
    val_frac: float = 0.2,
    seed_base: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    is_aug = _is_augmented_sources(train_val_src)
    base_srcs = np.array([str(s).split("_aug_")[0] for s in train_val_src], dtype=object)
    unique_base = np.unique(base_srcs)

    rng = np.random.default_rng(seed_base + int(skier_id))
    rng.shuffle(unique_base)

    split_idx = int(len(unique_base) * (1.0 - val_frac))
    train_base = unique_base[:split_idx]
    val_base = unique_base[split_idx:]

    train_mask = np.isin(base_srcs, train_base)
    val_mask = np.isin(base_srcs, val_base) & (~is_aug)
    return train_mask, val_mask


def split_train_val_aug_only(
    train_val_src: np.ndarray,
    skier_id,
    val_frac: float = 0.2,
    seed_base: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    is_aug = _is_augmented_sources(train_val_src)
    base_srcs = np.array([str(s).split("_aug_")[0] for s in train_val_src], dtype=object)
    unique_base = np.unique(base_srcs)

    rng = np.random.default_rng(seed_base + int(skier_id))
    rng.shuffle(unique_base)

    split_idx = int(len(unique_base) * (1.0 - val_frac))
    train_base = unique_base[:split_idx]
    val_base = unique_base[split_idx:]

    train_mask = np.isin(base_srcs, train_base) & is_aug
    val_mask = np.isin(base_srcs, val_base) & (~is_aug)
    return train_mask, val_mask


def flatten_sequences(x_seq: np.ndarray) -> np.ndarray:
    if x_seq.size == 0:
        return x_seq.reshape(0, 0)
    return x_seq.reshape(x_seq.shape[0], -1)


def standardize_seq_fit(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_seq_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean[None, None, :]) / std[None, None, :]).astype(np.float32, copy=False)


def median_filter_by_source(y_pred: np.ndarray, src: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size is None or kernel_size <= 1 or y_pred.size == 0:
        return y_pred

    from scipy.signal import medfilt

    out = y_pred.copy()
    start = 0
    while start < len(out):
        s = src[start]
        end = start + 1
        while end < len(out) and src[end] == s:
            end += 1

        block = out[start:end]
        k = min(kernel_size, block.size)
        if k % 2 == 0:
            k = max(1, k - 1)
        if k > 1:
            out[start:end] = medfilt(block, kernel_size=k).astype(out.dtype, copy=False)
        start = end
    return out


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def summarize_loso_results(results: dict) -> pd.DataFrame:
    rows = []
    for skier_id, r in results.items():
        row = {"skier_id": skier_id}
        row.update({k: r.get(k) for k in ["acc", "f1_macro"]})
        rows.append(row)

    df_res = pd.DataFrame(rows).sort_values("skier_id")
    if not df_res.empty:
        df_res.loc[len(df_res)] = {
            "skier_id": "mean",
            "acc": df_res["acc"].mean(),
            "f1_macro": df_res["f1_macro"].mean(),
        }
        df_res.loc[len(df_res)] = {
            "skier_id": "std",
            "acc": df_res["acc"].std(ddof=0),
            "f1_macro": df_res["f1_macro"].std(ddof=0),
        }
    return df_res
