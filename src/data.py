import ast
import os
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, METADATA_PATH


def load_raw_data(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    all_files = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".csv"):
                all_files.append(os.path.join(root, file))

    df_list = []
    for file in all_files:
        df = pd.read_csv(file)
        df["source_file"] = file
        df_list.append(df)

    if not df_list:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    return pd.concat(df_list, ignore_index=True)


def initial_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    if "Behavior" in df.columns:
        df["Behavior"] = df.groupby("source_file")["Behavior"].ffill()

    if "STYLE" in df.columns:
        df["STYLE"] = df.groupby("source_file")["STYLE"].ffill().bfill()

    cols_to_drop = [
        "Status",
        "bearingAccuracy_speedAccuracy_verticalAccuracy_horizontalAccuracy_speed_bearing_altitude_longitude_latitude",
        "MagnetometerUncalibrated",
        "TotalAcceleration",
        "GyroscopeUncalibrated",
    ]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    return df


def expand_list_columns(df: pd.DataFrame) -> pd.DataFrame:
    list_columns = []
    for col in df.columns:
        if df[col].dtype == "object" and not df[col].isna().all():
            sample_val = df[col].dropna().iloc[0]
            if isinstance(sample_val, str) and sample_val.startswith("["):
                list_columns.append(col)

    def _parse_list_cell(value):
        if isinstance(value, str) and value.startswith("["):
            return ast.literal_eval(value)
        return value

    for col in list_columns:
        df[col] = df[col].apply(_parse_list_cell)
        valid_sample = df[col].dropna().iloc[0]
        list_length = len(valid_sample)

        expanded_cols = [f"{col}_{i}" for i in range(list_length)]
        expanded_df = pd.DataFrame(df[col].tolist(), columns=expanded_cols, index=df.index)
        df = pd.concat([df, expanded_df], axis=1)
        df = df.drop(columns=[col])

    return df


def merge_metadata(df: pd.DataFrame, metadata_path: str | Path = METADATA_PATH) -> pd.DataFrame:
    if not os.path.exists(metadata_path):
        print(f"Metadata file {metadata_path} not found. Skipping merge.")
        return df

    metadata_df = pd.read_csv(metadata_path)

    def _strip_to_turns_labeled(path: str) -> str:
        p = str(path).replace("\\", "/")
        marker = "turns_labeled/"
        idx = p.find(marker)
        if idx >= 0:
            return p[idx + len(marker) :]
        return p

    def get_meta_key(path):
        path = _strip_to_turns_labeled(path)
        if path.endswith("/session_metadata.csv"):
            path = path.replace("/session_metadata.csv", "")
        return path

    metadata_df["match_key"] = metadata_df["id"].apply(get_meta_key)

    def get_data_key(path):
        path = _strip_to_turns_labeled(path)
        if path.endswith(".csv"):
            path = path.replace(".csv", "")
        if "_sp" in path:
            path = path.replace("_sp", "")
        return path

    df["match_key"] = df["source_file"].apply(get_data_key)
    df = df.merge(metadata_df[["match_key", "SKIER_ID"]], on="match_key", how="left")

    return df
