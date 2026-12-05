"""Сквозная проверка API, PostgreSQL, Redis и replay через Kafka."""
import json
import os
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import psycopg2

from src.data.feature_store import FEATURES, get_online_features

SAMPLE = dict(type="M", air_temp_k=298.1, process_temp_k=308.6, rot_speed_rpm=1551,
              torque_nm=42.8, tool_wear_min=0)
API_URL = os.getenv("PM_API_URL", "http://api:8000")
EXPECTED_REPLAY = min(int(os.getenv("LIMIT", "1000")), 9973)


def http(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    request = Request(API_URL + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def wait_until(label, condition, errors=(), seconds=150):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if condition():
                return
        except errors:
            pass
        time.sleep(2)
    raise RuntimeError(f"Timeout: {label}")


def main():
    wait_until("API", lambda: http("/health")["status"] == "ok", (URLError,))
    prediction = http("/predict", SAMPLE)
    assert 0 <= prediction["failure_probability"] <= 1
    assert len(http("/predict/batch", [SAMPLE, SAMPLE])) == 2
    assert set(get_online_features(1)) == set(FEATURES)

    with psycopg2.connect(os.environ["PG_DSN"]) as conn, conn.cursor() as cursor:
        for table, expected in {
            "raw.machine_data": 10000, "cleaned.machine_data": 9973,
            "cleaned.rejected_rows": 27, "features.machine_features": 9973,
            "enriched.machine_features": 9973,
        }.items():
            cursor.execute(f"SELECT count(*) FROM {table}")
            assert cursor.fetchone()[0] == expected, table

        def replay_complete():
            cursor.execute("""SELECT count(*) FROM enriched.predictions
                              JOIN (SELECT udi FROM cleaned.machine_data ORDER BY udi LIMIT %s)
                              AS replay USING (udi)""", (EXPECTED_REPLAY,))
            return cursor.fetchone()[0] == EXPECTED_REPLAY

        wait_until("Kafka replay", replay_complete)

    samples = []
    for _ in range(100):
        start = time.perf_counter()
        http("/predict", SAMPLE)
        samples.append((time.perf_counter() - start) * 1000)
    print(f"PASS: API, PostgreSQL, Redis and Kafka ({EXPECTED_REPLAY} predictions).")
    print(f"HTTP p95 (including network and response): {sorted(samples)[94]:.2f} ms")


if __name__ == "__main__":
    main()

