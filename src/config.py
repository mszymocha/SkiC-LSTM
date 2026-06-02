from pathlib import Path

SEED = 42

WINDOW = 12
STEP = 1
EPOCHS = 45
BATCH_SIZE = 128
PATIENCE = 5
MIN_DELTA = 1e-5
MEDIAN_KERNEL = 11

DENSE_LOSS_LAST_WEIGHT = 3.0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "turns_labeled"
METADATA_PATH = PROJECT_ROOT / "data" / "all_session_metadata.csv"

LABEL_COL = "Behavior"
STYLE_COL = "STYLE"

EXCLUDE_COLS = {
    LABEL_COL,
    STYLE_COL,
    "source_file",
    "time",
    "match_key",
    "SKIER_ID",
    "is_augmented",
    "target",
    "style_value",
    "q0",
    "q2",
    "q3",
    "Orientation_0",
    "Orientation_1",
    "Orientation_6",
    "Magnetometer_0",
    "Magnetometer_1",
    "Magnetometer_2",
    "Gyroscope_0",
    "Mag_2_diff",
    "Accelerometer_1_Std",
    "Gyroscope_1_Std",
    "Jerk_1_Mean",
    "Accelerometer_1",
    "Gyroscope_2",
    "Accelerometer_2_Std",
    "Gyroscope_1_Mean",
    "Accelerometer_2",
    "Gravity_2",
    "q1",
    "Jerk_1",
    "Gyroscope_0_Std",
    "Gyroscope_2_Std",
    "Acc_Mag_Std",
    "Jerk_2_Std",
    "pitch",
    "SKIER_LEVEL_ORDINAL",
    "Accelerometer_0_Std",
    "Jerk_Mag_Mean",
    "Acc_Mag_Mean",
    "Jerk_0_Std",
    "Jerk_1_Std",
    "Jerk_0",
    "Orientation_3",
}

FEATURE_COLS = [
    "Orientation_2",
    "Orientation_4",
    "Orientation_5",
    "Accelerometer_0",
    "Gyroscope_1",
    "Gravity_0",
    "Gravity_1",
    "roll",
    "yaw",
    "Mag_0_diff",
    "Mag_1_diff",
    "Acc_Mag",
    "Jerk_2",
    "Jerk_Mag",
    "Gyro_Mag",
    "yaw_Grad",
    "yaw_Grad2",
    "Accelerometer_0_Mean",
    "Accelerometer_1_Mean",
    "Accelerometer_2_Mean",
    "Gyroscope_0_Mean",
    "Gyroscope_2_Mean",
    "Gyro_Mag_Mean",
    "Gyro_Mag_Std",
    "Jerk_Mag_Std",
    "Jerk_0_Mean",
    "Jerk_2_Mean",
    "yaw_Grad_Mean",
    "yaw_Grad_Std",
    "yaw_Grad2_Mean",
    "yaw_Grad2_Std",
]

STYLES_MAP = {
    "carving_short": "carving",
    "carving_long": "carving",
    "skidded_short": "skidded",
    "skidded_long": "skidded",
    "snowplow": "snowplow",
    "Carving_Short": "carving",
    "Carving_Long": "carving",
    "Skidded_Short": "skidded",
    "Skidded_Long": "skidded",
    "Snowplow": "snowplow",
    "quick": "quick",
}
