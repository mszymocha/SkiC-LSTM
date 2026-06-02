import os
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message=".*TensorFlow.*")
warnings.filterwarnings("ignore", message=".*STS model.*")

try:
    visible_devices = tf.config.get_visible_devices("GPU")
    if visible_devices:
        tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

from tsgm.models.augmentations import WindowWarping  # noqa: E402


def find_label_segments(ts_labels: np.ndarray) -> List[Tuple[int, int]]:
    if len(ts_labels) == 0:
        return []

    segments = []
    start = 0
    current_label = ts_labels[0]

    for i in range(1, len(ts_labels)):
        if ts_labels[i] != current_label:
            segments.append((start, i))
            start = i
            current_label = ts_labels[i]

    segments.append((start, len(ts_labels)))
    return segments


def augment_series_with_window_warping(
    series: np.ndarray,
    ts_labels: np.ndarray,
    window_ratio: float = 0.3,
    scale: float = 1.0,
    min_seg_len: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    series_aug = np.zeros_like(series)
    labels_aug = ts_labels.copy()

    segments = find_label_segments(ts_labels)
    augmenter = WindowWarping()

    for start, end in segments:
        seg_len = end - start
        segment_data = series[start:end]

        if seg_len < min_seg_len:
            series_aug[start:end] = segment_data
            continue

        segment_batch = segment_data[np.newaxis, :, :]

        try:
            augmented_batch = augmenter.generate(
                X=segment_batch,
                n_samples=1,
                window_ratio=window_ratio,
                scales=(scale, scale),
            )

            if hasattr(augmented_batch, "shape") and augmented_batch.shape == segment_batch.shape:
                series_aug[start:end] = augmented_batch[0]
            else:
                series_aug[start:end] = segment_data
        except Exception:
            series_aug[start:end] = segment_data

    return series_aug, labels_aug


def window_warp_augment_dataframe(
    frame: pd.DataFrame,
    label_col: str = "target",
    feature_cols: Optional[List[str]] = None,
    exact_scales: List[float] = [0.5, 0.75, 1.25, 1.5],
    window_ratio: float = 0.3,
    min_seg_len: int = 15,
) -> pd.DataFrame:
    if feature_cols is None:
        exclude = {
            label_col,
            "source_file",
            "time",
            "match_key",
            "SKIER_ID",
            "is_augmented",
            "Behavior",
            "STYLE",
            "style_value",
        }
        feature_cols = [
            c for c in frame.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(frame[c])
        ]

    augmented_dfs = []
    total_files = len(frame["source_file"].unique())

    print(f"Creating {len(exact_scales)} augmented copies per file with scales: {exact_scales}")

    for idx, src_file in enumerate(frame["source_file"].unique()):
        file_data = frame[frame["source_file"] == src_file].copy()

        if "time" in file_data.columns:
            file_data = file_data.sort_values("time").reset_index(drop=True)

        if label_col not in file_data.columns or file_data[label_col].isna().all():
            continue

        series = file_data[feature_cols].to_numpy(dtype=np.float32)
        ts_labels = file_data[label_col].to_numpy(dtype=np.int64)

        for i, scale in enumerate(exact_scales):
            series_aug, _ = augment_series_with_window_warping(
                series=series,
                ts_labels=ts_labels,
                window_ratio=window_ratio,
                scale=scale,
                min_seg_len=min_seg_len,
            )

            aug_df = file_data.copy()
            aug_df[feature_cols] = series_aug
            aug_df["source_file"] = src_file + f"_aug_{i}_scale{scale}"
            augmented_dfs.append(aug_df)

        if (idx + 1) % 20 == 0:
            print(f"  Augmented {idx + 1}/{total_files} files...")

    if not augmented_dfs:
        return frame.iloc[0:0]

    result = pd.concat(augmented_dfs, ignore_index=True)
    print(f"Created {len(result)} augmented rows ({len(exact_scales)} copies * {total_files} files)")
    return result
