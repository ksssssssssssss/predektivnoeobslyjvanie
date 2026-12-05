from unittest.mock import MagicMock, patch
import numpy as np, psycopg2, pytest
from src import etl_pipeline
from src.models import train
from streaming import consumer, producer


def _pg():
    try:
        return psycopg2.connect(etl_pipeline.DSN)
    except Exception:
        pytest.skip("PostgreSQL недоступен")


def test_etl_layers_consistent():
    conn = _pg(); conn.close()
    etl_pipeline.main()
    with psycopg2.connect(etl_pipeline.DSN) as c, c.cursor() as cur:
        cur.execute("select (select count(*) from raw.machine_data),(select count(*) from cleaned.machine_data),"
                    "(select count(*) from cleaned.rejected_rows),(select count(*) from features.machine_features),"
                    "(select count(*) from enriched.machine_features)")
        raw, cl, rej, ft, en = cur.fetchone()
        assert raw == cl + rej and cl == ft == en
        cur.execute("select count(*) from features.machine_features where temp_diff_k is null")
        assert cur.fetchone()[0] == 0
        cur.execute("select features.backfill_features(1, 10)")
        assert cur.fetchone()[0] == 10


def test_sql_features_match_python():
    from src.utils.features import build_features, FEATURES
    _pg().close()
    with psycopg2.connect(etl_pipeline.DSN) as c, c.cursor() as cur:
        cur.execute("select m.type, e.air_temp_k, e.process_temp_k, e.rot_speed_rpm, e.torque_nm, e.tool_wear_min, "
                    + ",".join("e." + f for f in FEATURES) +
                    " from enriched.machine_features e join cleaned.machine_data m using(udi) limit 200")
        for row in cur.fetchall():
            py = build_features(*row[:6])
            for k, v in zip(FEATURES, row[6:]):
                assert py[k] == pytest.approx(float(v), rel=1e-6)


def test_pick_threshold_and_metrics():
    y = np.array([0] * 90 + [1] * 10); p = np.concatenate([np.linspace(0, .6, 90), np.linspace(.5, 1, 10)])
    thr, fpr, tpr = train.pick_threshold(y, p)
    assert tpr >= train.THR_RECALL
    m = train.metrics(y, p, thr)
    assert m["recall"] >= train.THR_RECALL and m["tp"] + m["fn"] == 10 and 0 <= m["fpr"] <= 1


def test_load_returns_enriched_with_failure_type():
    _pg().close()
    df = train.load()
    assert {"target", "failure_type"} <= set(df.columns) and len(df) > 9000


def test_consumer_save_executes_upsert_and_commits():
    conn = MagicMock()
    consumer.save(conn, 5, 0.7, True)
    conn.commit.assert_called_once()
    assert "ON CONFLICT" in conn.cursor.return_value.__enter__.return_value.execute.call_args[0][0]


def test_producer_rows_reads_db():
    _pg().close()
    rows = list(producer.rows(limit=3))
    assert len(rows) == 3 and rows[0]["udi"] == 1


def test_consumer_run_processes_messages():
    rec = MagicMock(topic="sensor.readings", partition=0, offset=0, value={"udi": 1, "type": "L", "air_temp_k": 298.1, "process_temp_k": 308.6,
                           "rot_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0})
    fake_consumer = MagicMock(); fake_consumer.__iter__.return_value = iter([rec, rec])
    with patch.object(consumer, "KafkaConsumer", return_value=fake_consumer), \
         patch.object(consumer.psycopg2, "connect", return_value=MagicMock()):
        assert consumer.run(max_messages=2) == 2
    assert fake_consumer.commit.call_count == 2


def test_make_producer_configured_for_reliability():
    with patch.object(producer, "KafkaProducer") as kp:
        producer.make_producer()
    kw = kp.call_args.kwargs
    assert kw["acks"] == "all" and kw["retries"] >= 3
