"""Воспроизведение показаний из PostgreSQL через Kafka."""
import json
import os
import time
from contextlib import closing

import psycopg2
from kafka import KafkaProducer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "sensor.readings")
PG_DSN = os.getenv("PG_DSN", "host=localhost user=postgres dbname=pm")


def make_producer():
    return KafkaProducer(
        bootstrap_servers=BOOTSTRAP, acks="all", retries=5, linger_ms=20,
        key_serializer=lambda key: str(key).encode(),
        value_serializer=lambda value: json.dumps(value).encode(),
    )


def rows(limit=None):
    query = """SELECT udi, type, air_temp_k, process_temp_k, rot_speed_rpm, torque_nm, tool_wear_min
               FROM cleaned.machine_data ORDER BY udi LIMIT %s"""
    with closing(psycopg2.connect(PG_DSN)) as conn, conn.cursor() as cursor:
        cursor.execute(query, (limit,))
        columns = [column.name for column in cursor.description]
        for row in cursor:
            yield dict(zip(columns, row))


def run(limit=None, rate=None, producer=None):
    client = make_producer() if producer is None else producer
    errors = []
    queued = 0
    try:
        for message in rows(limit):
            client.send(TOPIC, key=message["udi"], value=message).add_errback(errors.append)
            queued += 1
            if rate:
                time.sleep(1 / rate)
        client.flush()
    finally:
        if producer is None:
            client.close(timeout=5)
    return queued, len(errors)


if __name__ == "__main__":
    queued, failed = run(limit=int(os.getenv("LIMIT", "1000")))
    print(f"queued={queued}, failed={failed}")
    raise SystemExit(1 if failed else 0)
