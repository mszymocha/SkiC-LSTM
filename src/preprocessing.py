from typing import List, Optional

import numpy as np
import pandas as pd

from src.config import LABEL_COL, STEP, STYLE_COL, WINDOW


def q_to_euler(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    pitch = np.where(np.abs(sinp) >= 1, np.sign(sinp) * np.pi / 2, np.arcsin(sinp))

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.stack([roll, pitch, yaw], axis=1)


def unwrap_signal(signal: np.ndarray) -> np.ndarray:
    signal = np.array(signal)
    deltas = np.diff(signal, prepend=0)
    shifts = np.zeros_like(deltas)
    shifts[deltas > np.pi] = -2 * np.pi
    shifts[deltas < -np.pi] = 2 * np.pi
    cumulative_shift = np.cumsum(shifts)
    unwrapped_signal = signal + cumulative_shift
    return unwrapped_signal


def process_orientations(df: pd.DataFrame) -> pd.DataFrame:
    filtered_df_list: List[pd.DataFrame] = []

    for file in df["source_file"].unique():
        temp_df = df[df["source_file"] == file].copy()

        quaternions = temp_df[["Orientation_0", "Orientation_1", "Orientation_2", "Orientation_3"]].values

        quat_df = pd.DataFrame(quaternions, columns=["q0", "q1", "q2", "q3"], index=temp_df.index)

        euler_angles = q_to_euler(quaternions)
        euler_df = pd.DataFrame(euler_angles, columns=["roll", "pitch", "yaw"], index=temp_df.index)

        euler_df["yaw"] = unwrap_signal(euler_df["yaw"].to_numpy())

        if "Orientation_6" in temp_df.columns:
            temp_df["Orientation_6"] = unwrap_signal(temp_df["Orientation_6"].to_numpy())

        temp_df = pd.concat([temp_df, quat_df, euler_df], axis=1)
        filtered_df_list.append(temp_df)

    return pd.concat(filtered_df_list, ignore_index=True)


def apply_ema_filter(
    frame: pd.DataFrame,
    columns: List[str],
    alpha: float = 0.2,
    key: Optional[str] = None,
    group_key: Optional[str] = None,
) -> pd.DataFrame:
    key_name = group_key if group_key is not None else key

    if not columns:
        return frame

    def ema_1d(values: np.ndarray) -> np.ndarray:
        n = len(values)
        output = np.zeros_like(values)
        if n == 0:
            return output
        output[0] = values[0]
        ema = values[0]
        for i in range(1, n):
            ema = alpha * values[i] + (1 - alpha) * ema
            output[i] = ema
        return output

    target_cols = [col for col in columns if col in frame.columns]
    if not target_cols:
        return frame

    if key_name and key_name in frame.columns:
        for _, group in frame.groupby(key_name, sort=False):
            ordered = group.sort_values("time") if "time" in group.columns else group
            idx = ordered.index
            for col in target_cols:
                series = ordered[col]
                if not pd.api.types.is_numeric_dtype(series):
                    continue
                smoothed = ema_1d(series.to_numpy())
                frame.loc[idx, col] = smoothed
    else:
        ordered = frame.sort_values("time") if "time" in frame.columns else frame
        idx = ordered.index
        for col in target_cols:
            series = ordered[col]
            if not pd.api.types.is_numeric_dtype(series):
                continue
            smoothed = ema_1d(series.to_numpy())
            frame.loc[idx, col] = smoothed
    return frame


def _raw_axis_columns(frame: pd.DataFrame, prefix: str) -> List[str]:
    cols = []
    for col in frame.columns:
        if not col.startswith(prefix):
            continue
        suffix = col[len(prefix):]
        if suffix.isdigit():
            cols.append(col)
    return cols


def grouped_diff(
    frame: pd.DataFrame,
    column: str,
    *,
    key: str = "source_file",
    time_col: str = "time",
    fill_value: float = 0.0,
) -> pd.Series:
    out = pd.Series(fill_value, index=frame.index, dtype="float64")
    if column not in frame.columns:
        return out

    if key not in frame.columns:
        ordered = frame.sort_values(time_col) if time_col in frame.columns else frame
        out.loc[ordered.index] = ordered[column].diff().fillna(fill_value).to_numpy()
        return out

    for _, group in frame.groupby(key, sort=False):
        ordered = group.sort_values(time_col) if time_col in group.columns else group
        out.loc[ordered.index] = ordered[column].diff().fillna(fill_value).to_numpy()
    return out


def grouped_gradient(
    frame: pd.DataFrame,
    column: str,
    *,
    dt: float = 0.1,
    key: str = "source_file",
    time_col: str = "time",
) -> pd.Series:
    out = pd.Series(0.0, index=frame.index, dtype="float64")
    if column not in frame.columns:
        return out

    if key not in frame.columns:
        groups = [(None, frame)]
    else:
        groups = frame.groupby(key, sort=False)

    for _, group in groups:
        ordered = group.sort_values(time_col) if time_col in group.columns else group
        idx = ordered.index
        values = ordered[column].to_numpy(dtype=np.float64)
        if values.size <= 1:
            grad = np.zeros_like(values, dtype=np.float64)
        else:
            grad = np.gradient(values, dt)
        out.loc[idx] = grad
    return out


def add_physics_features(
    frame: pd.DataFrame,
    roll_window: int = WINDOW,
    dt: float = 0.1,
    acc_cols: Optional[List[str]] = None,
    gyro_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    f = frame.copy()

    if acc_cols is None:
        acc_cols = _raw_axis_columns(f, "Accelerometer_")
    else:
        acc_cols = [c for c in acc_cols if c in f.columns]

    if gyro_cols is None:
        gyro_cols = _raw_axis_columns(f, "Gyroscope_")
    else:
        gyro_cols = [c for c in gyro_cols if c in f.columns]

    jerk_cols = []
    if acc_cols:
        f["Acc_Mag"] = np.linalg.norm(f[acc_cols].values, axis=1)
        jerk = f.groupby("source_file", sort=False)[acc_cols].diff().fillna(0.0) / dt

        jerk_cols = [f"Jerk_{c.split('_')[-1]}" for c in acc_cols]
        f[jerk_cols] = jerk

        f["Jerk_Mag"] = np.linalg.norm(jerk.values, axis=1)

    if gyro_cols:
        f["Gyro_Mag"] = np.linalg.norm(f[gyro_cols].values, axis=1)

    if "yaw" in f.columns:
        f["yaw_Grad"] = grouped_gradient(f, "yaw", dt=dt, key="source_file")
        f["yaw_Grad2"] = grouped_gradient(f, "yaw_Grad", dt=dt, key="source_file")

    target_cols = acc_cols + gyro_cols + [
        "Acc_Mag",
        "Gyro_Mag",
        "Jerk_Mag",
    ] + jerk_cols + [
        "yaw_Grad",
        "yaw_Grad2",
    ]

    for col in target_cols:
        if col not in f.columns:
            continue
        grouped = f.groupby("source_file", sort=False)[col]
        f[f"{col}_Mean"] = grouped.transform(
            lambda s: s.rolling(window=roll_window, min_periods=1).mean()
        )
        f[f"{col}_Std"] = grouped.transform(
            lambda s: s.rolling(window=roll_window, min_periods=1).std()
        ).fillna(0)

    return f


def make_sequences(
    frame: pd.DataFrame,
    feature_cols: List[str],
    window: int = WINDOW,
    step: int = STEP,
):
    sequences, labels, sources, styles, skier_ids = [], [], [], [], []

    if LABEL_COL not in frame.columns:
        raise ValueError(f"Label column {LABEL_COL} missing")

    target_col = "target"

    for src, group in frame.groupby("source_file", sort=False):
        group = group.sort_values("time") if "time" in group.columns else group
        style_series = group[STYLE_COL].dropna()
        if style_series.empty:
            continue

        style_value = style_series.iloc[0]
        skier_id = group["SKIER_ID"].iloc[0] if "SKIER_ID" in group.columns else -1

        feats = group[feature_cols].to_numpy(dtype=np.float32)
        targets = group[target_col].to_numpy(dtype=np.int64)

        if len(group) < window:
            continue

        for start in range(0, len(group) - window + 1, step):
            end = start + window
            window_target = targets[start:end]
            if window_target.size == 0:
                continue

            sequences.append(feats[start:end])
            labels.append(window_target.copy())
            sources.append(src)
            styles.append(style_value)
            skier_ids.append(skier_id)

    return (
        np.stack(sequences).astype(np.float32),
        np.stack(labels).astype(np.int64),
        np.array(sources),
        np.array(styles, dtype=object),
        np.array(skier_ids),
    )
