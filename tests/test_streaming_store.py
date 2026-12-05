import os
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from src.utils.model_io import load_model
from streaming import consumer, producer
from src.data import feature_store as fs

MSG = {"udi": 1, "type": "L", "air_temp_k": 298.1, "process_temp_k": 308.6, "rot_speed_rpm": 1551,
       "torque_nm": 42.8, "tool_wear_min": 0}


RECORD = SimpleNamespace(value=MSG, topic="sensor.readings", partition=2, offset=41)


def test_score_returns_prob_and_flag():
    m, meta = load_model()
    p, flag = consumer.score(MSG, m, meta["threshold"])
    assert 0 <= p <= 1 and isinstance(flag, bool)


def test_offset_committed_only_after_successful_save(monkeypatch):
    m, meta = load_model(); cons = MagicMock(); calls = []
    monkeypatch.setattr(consumer, "save", lambda *a: calls.append("save"))
    cons.commit.side_effect = lambda: calls.append("commit")
    consumer.process_and_commit(RECORD, cons, MagicMock(), m, meta["threshold"])
    assert calls == ["save", "commit"]
    offsets, = cons.commit.call_args.args
    partition, = offsets
    assert (partition.topic, partition.partition) == ("sensor.readings", 2)
    assert offsets[partition].offset == 42


def test_no_commit_when_save_fails(monkeypatch):
    m, meta = load_model(); cons = MagicMock()
    def boom(*a): raise RuntimeError("db down")
    monkeypatch.setattr(consumer, "save", boom)
    with pytest.raises(RuntimeError):
        consumer.process_and_commit(RECORD, cons, MagicMock(), m, meta["threshold"])
    cons.commit.assert_not_called()


def test_producer_sends_with_key(monkeypatch):
    p = MagicMock()
    monkeypatch.setattr(producer, "rows", lambda limit=None: iter([MSG, {**MSG, "udi": 2}]))
    sent, errs = producer.run(producer=p)
    assert sent == 2 and errs == 0 and p.send.call_args_list[0].kwargs["key"] == 1
    p.flush.assert_called_once()


def test_online_store_roundtrip_with_redis():
    import redis
    r = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True)
    try:
        r.ping()
    except Exception:
        pytest.skip("Redis недоступен")
    n = fs.materialize(limit=50, r=r)
    f = fs.get_online_features(1, r=r)
    assert n == 50 and set(f) == set(fs.FEATURES) and fs.get_online_features(10**9, r=r) is None
