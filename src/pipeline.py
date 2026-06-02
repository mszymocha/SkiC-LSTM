from __future__ import annotations

import pandas as pd

from src.augmentation import window_warp_augment_dataframe
from src.config import (
    DATA_DIR,
    EXCLUDE_COLS,
    FEATURE_COLS,
    LABEL_COL,
    SEED,
    STEP,
    STYLE_COL,
    WINDOW,
)
from src.data import expand_list_columns, initial_cleaning, load_raw_data, merge_metadata
from src.preprocessing import (
    add_physics_features,
    apply_ema_filter,
    grouped_diff,
    make_sequences,
    process_orientations,
)
from src.utils import set_seeds

SKIER_LEVEL_BY_ID = {
    1: "intermediate",
    2: "beginner",
    4: "advanced",
    5: "beginner",
    6: "intermediate",
    8: "advanced",
    9: "intermediate",
    10: "intermediate",
    11: "expert",
}

EMA_ALPHA_BY_LEVEL = {
    "beginner": 0.15,
    "intermediate": 0.25,
    "advanced": 0.35,
    "expert": 0.45,
    "missing": 0.25,
}


def _raw_axis_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    cols = []
    for col in frame.columns:
        if not col.startswith(prefix):
            continue
        suffix = col[len(prefix):]
        if suffix.isdigit():
            cols.append(col)
    return cols


def _augmentation_feature_columns(frame: pd.DataFrame, acc_cols: list[str], gyro_cols: list[str]) -> list[str]:
    aug_feature_cols = (
        acc_cols
        + gyro_cols
        + [c for c in frame.columns if c.startswith("Gravity_")]
        + [c for c in frame.columns if c.startswith("Magnetometer_")]
        + [c for c in frame.columns if c.startswith("Orientation_")]
        + ["roll", "pitch", "yaw", "q0", "q1", "q2", "q3"]
    )
    return [c for c in aug_feature_cols if c in frame.columns]


def prepare_full_data(
    *,
    data_dir: str = DATA_DIR,
    feature_cols: list[str] = FEATURE_COLS,
    window: int = WINDOW,
    step: int = STEP,
    min_rides_per_skier: int = 5,
    ema_alpha: float | None = None,
    ema_alpha_by_level: dict[str, float] | None = None,
) -> tuple[tuple, list[int], int, dict[int, str]]:
    set_seeds(SEED)

    print("Loading data...")
    df = load_raw_data(data_dir)
    df = initial_cleaning(df)
    df = expand_list_columns(df)

    print("Processing orientations...")
    df = process_orientations(df)
    df = merge_metadata(df)

    ride_counts = df.groupby("SKIER_ID")["source_file"].nunique()
    valid_skiers = ride_counts[ride_counts >= min_rides_per_skier].index.tolist()
    print(f"Valid skiers: {valid_skiers}")

    acc_cols = _raw_axis_columns(df, "Accelerometer_")
    gyro_cols = _raw_axis_columns(df, "Gyroscope_")

    processed_df = df.copy()

    cols_to_smooth = [
        c
        for c in processed_df.columns
        if c not in EXCLUDE_COLS
        and ("Mag" in c or "Accelerometer" in c or "Gyroscope" in c)
        and "Mean" not in c
        and "Std" not in c
        and pd.api.types.is_numeric_dtype(processed_df[c])
    ]
    if "source_file" in processed_df.columns and "SKIER_ID" in processed_df.columns:
        smoothed_parts = []
        resolved_alpha_by_level = EMA_ALPHA_BY_LEVEL if ema_alpha_by_level is None else ema_alpha_by_level
        for _, group in processed_df.groupby("source_file", sort=False):
            group_copy = group.copy()
            skier_raw = group_copy["SKIER_ID"].iloc[0]
            try:
                skier_id = int(skier_raw)
            except (TypeError, ValueError):
                skier_id = None
            skier_level = SKIER_LEVEL_BY_ID.get(skier_id, "missing")
            alpha = float(ema_alpha) if ema_alpha is not None else resolved_alpha_by_level.get(
                skier_level,
                resolved_alpha_by_level.get("missing", EMA_ALPHA_BY_LEVEL["missing"]),
            )
            smoothed_parts.append(apply_ema_filter(group_copy, cols_to_smooth, alpha=alpha, key=None))
        processed_df = pd.concat(smoothed_parts).sort_index()
    else:
        fallback_alpha = float(ema_alpha) if ema_alpha is not None else (
            ema_alpha_by_level.get("missing", EMA_ALPHA_BY_LEVEL["missing"])
            if ema_alpha_by_level is not None
            else EMA_ALPHA_BY_LEVEL["missing"]
        )
        processed_df = apply_ema_filter(processed_df, cols_to_smooth, alpha=fallback_alpha, key="source_file")
    
    for i in range(3):
        col = f"Magnetometer_{i}"
        if col in processed_df.columns:
            processed_df[f"Mag_{i}_diff"] = grouped_diff(processed_df, col, key="source_file", fill_value=0.0)


    label_map = {label: i for i, label in enumerate(sorted(df[LABEL_COL].dropna().unique()))}
    idx_to_label = {i: label for label, i in label_map.items()}

    processed_df.loc[:, "target"] = processed_df[LABEL_COL].map(label_map)
    processed_df.loc[:, "style_value"] = processed_df[STYLE_COL]
    processed_df = processed_df.dropna(subset=["target", "style_value"]).copy()
    processed_df.loc[:, "target"] = processed_df["target"].astype(int)

    base_proc = add_physics_features(
        processed_df,
        roll_window=window,
        acc_cols=acc_cols,
        gyro_cols=gyro_cols,
    )
    base_proc["is_augmented"] = False

    augmented_input = pd.concat([base_proc], ignore_index=True)

    print("Running augmentation...")
    aug_feature_cols = _augmentation_feature_columns(augmented_input, acc_cols, gyro_cols)
    print(f"Augmenting {len(aug_feature_cols)} feature columns: {aug_feature_cols[:5]}...")

    aug_proc = window_warp_augment_dataframe(
        frame=augmented_input,
        label_col="target",
        feature_cols=aug_feature_cols,
        exact_scales=[0.5, 0.75, 1.25, 1.5],
        window_ratio=1,
        min_seg_len=10,
    )

    if len(aug_proc) > 0:
        aug_proc = add_physics_features(
            aug_proc,
            roll_window=window,
            acc_cols=acc_cols,
            gyro_cols=gyro_cols,
        )
        aug_proc["is_augmented"] = True
        print(f"Created {len(aug_proc)} augmented rows from {aug_proc['source_file'].nunique()} augmented files")
    else:
        print("Warning: No augmented data created")

    final_df = pd.concat([base_proc, aug_proc], ignore_index=True)
    print(f"Total rows after augmentation: {len(final_df)}")
    print(
        f"Base files: {base_proc['source_file'].nunique()}, Augmented files: "
        f"{aug_proc['source_file'].nunique() if len(aug_proc) > 0 else 0}"
    )

    print("Generating sequences...")
    print(f"Using {len(feature_cols)} features: {feature_cols[:10]}...")
    full_data = make_sequences(final_df, feature_cols, window, step)
    print(f"Total sequences generated: {full_data[0].shape[0]} | Feature shape: {full_data[0].shape}")

    n_classes = len(label_map)
    return full_data, valid_skiers, n_classes, idx_to_label
