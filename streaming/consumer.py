"""Оценка сообщений Kafka и фиксация offset после записи результата."""
import json
import os
from contextlib import closing

import psycopg2
from kafka import KafkaConsumer, TopicPartition
from kafka.structs import OffsetAndMetadata

from src.utils.features import build_features, to_frame
from src.utils.model_io import load_model

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "sensor.readings")
GROUP = os.getenv("KAFKA_GROUP", "pm-scoring")
PG_DSN = os.getenv("PG_DSN", "host=localhost user=postgres dbname=pm")

def score(message, model, threshold):
    features = build_features(message["type"], message["air_temp_k"], message["process_temp_k"],
                              message["rot_speed_rpm"], message["torque_nm"], message["tool_wear_min"])
    probability = float(model.predict_proba(to_frame(features))[0, 1])
    return probability, probability >= threshold


def save(conn, udi, probability, flag):
    with conn.cursor() as cursor:
        cursor.execute(
            """INSERT INTO enriched.predictions (udi, failure_probability, failure_predicted)
               VALUES (%s, %s, %s) ON CONFLICT (udi) DO UPDATE SET
               failure_probability=EXCLUDED.failure_probability,
               failure_predicted=EXCLUDED.failure_predicted, scored_at=now()""",
            (udi, probability, flag),
        )
    conn.commit()


def process_and_commit(record, consumer, conn, model, threshold):
    message = record.value
    probability, flag = score(message, model, threshold)
    save(conn, message["udi"], probability, flag)
    partition = TopicPartition(record.topic, record.partition)
    consumer.commit({partition: OffsetAndMetadata(record.offset + 1, "")})


def run(max_messages=None):
    model, meta = load_model()
    with closing(psycopg2.connect(PG_DSN)) as conn:
        consumer = KafkaConsumer(TOPIC, bootstrap_servers=BOOTSTRAP, group_id=GROUP,
                                 enable_auto_commit=False, auto_offset_reset="earliest",
                                 value_deserializer=json.loads)
        with closing(consumer):
            processed = 0
            for record in consumer:
                process_and_commit(record, consumer, conn, model, meta["threshold"])
                processed += 1
                if max_messages and processed >= max_messages:
                    break
            return processed


if __name__ == "__main__":
    print("processed:", run())
