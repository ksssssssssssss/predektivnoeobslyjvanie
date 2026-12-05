"""Единая функция признаков (идентична SQL-слою features/enriched)."""
import math
import pandas as pd

TYPE_MAP = {"L": 0, "M": 1, "H": 2}
FEATURES = ["type_ord", "air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min",
            "temp_diff_k", "power_w", "wear_torque", "low_diff_low_rpm", "power_out_of_range", "high_wear"]


def build_features(type_: str, air_temp_k: float, process_temp_k: float, rot_speed_rpm: float,
                   torque_nm: float, tool_wear_min: float) -> dict:
    temp_diff = process_temp_k - air_temp_k
    power = torque_nm * rot_speed_rpm * 2 * math.pi / 60
    return {
        "type_ord": TYPE_MAP[type_], "air_temp_k": air_temp_k, "process_temp_k": process_temp_k,
        "rot_speed_rpm": rot_speed_rpm, "torque_nm": torque_nm, "tool_wear_min": tool_wear_min,
        "temp_diff_k": temp_diff, "power_w": power, "wear_torque": tool_wear_min * torque_nm,
        "low_diff_low_rpm": int(temp_diff < 8.6 and rot_speed_rpm < 1380),
        "power_out_of_range": int(power < 3500 or power > 9000),
        "high_wear": int(tool_wear_min >= 200),
    }


def to_frame(feats: dict) -> pd.DataFrame:
    return pd.DataFrame([feats])[FEATURES]
