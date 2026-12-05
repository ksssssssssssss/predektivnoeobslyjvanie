import time
import pytest
from fastapi.testclient import TestClient
from api.main import app

OK = {"type": "L", "air_temp_k": 298.1, "process_temp_k": 308.6, "rot_speed_rpm": 1551,
      "torque_nm": 42.8, "tool_wear_min": 0}
# перегрузка: большой износ и момент (OSF) + мощность вне диапазона
RISKY = {"type": "L", "air_temp_k": 298.0, "process_temp_k": 308.0, "rot_speed_rpm": 1300,
         "torque_nm": 68.0, "tool_wear_min": 230}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_normal_machine_not_flagged(client):
    r = client.post("/predict", json=OK).json()
    assert r["failure_predicted"] is False and 0 <= r["failure_probability"] <= 1


def test_risky_machine_flagged(client):
    assert client.post("/predict", json=RISKY).json()["failure_predicted"] is True


@pytest.mark.parametrize("field,val", [("type", "X"), ("rot_speed_rpm", -5), ("torque_nm", 1e6),
                                       ("air_temp_k", 10)])
def test_validation(client, field, val):
    assert client.post("/predict", json={**OK, field: val}).status_code == 422


def test_missing_field(client):
    bad = dict(OK); bad.pop("torque_nm")
    assert client.post("/predict", json=bad).status_code == 422


def test_batch_and_limits(client):
    assert len(client.post("/predict/batch", json=[OK, RISKY]).json()) == 2
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_latency_under_50ms(client):
    client.post("/predict", json=OK)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter(); client.post("/predict", json=OK); ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    assert ts[int(len(ts) * 0.95)] < 50
