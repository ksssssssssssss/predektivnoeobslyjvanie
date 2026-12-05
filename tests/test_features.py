import math
from src.utils.features import build_features, to_frame, FEATURES


def test_feature_formulas():
    f = build_features("L", 298.0, 308.0, 1500, 40.0, 100)
    assert f["temp_diff_k"] == 10.0
    assert math.isclose(f["power_w"], 40 * 1500 * 2 * math.pi / 60)
    assert f["wear_torque"] == 4000
    assert f["type_ord"] == 0


def test_flags():
    f = build_features("H", 300, 308, 1300, 40, 210)
    assert f["low_diff_low_rpm"] == 1 and f["high_wear"] == 1 and f["type_ord"] == 2
    g = build_features("M", 300, 312, 1600, 40, 10)
    assert g["low_diff_low_rpm"] == 0 and g["high_wear"] == 0


def test_frame_column_order():
    assert list(to_frame(build_features("M", 300, 310, 1500, 40, 0)).columns) == FEATURES
