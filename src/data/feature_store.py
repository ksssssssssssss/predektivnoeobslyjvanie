"""Feature Store: offline = PostgreSQL (features/enriched), online = Redis."""
import os
from contextlib import closing
import psycopg2, redis
from src.utils.features import FEATURES

PG_DSN = os.getenv("PG_DSN", "host=/tmp user=postgres dbname=pm")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
PREFIX = "machine:"


def get_redis():
    return redis.Redis.from_url(REDIS_URL, decode_responses=True)


def materialize(limit=None, batch=1000, r=None, dsn=PG_DSN) -> int:
    """Offline -> online: переносит последние значения признаков в Redis (HASH на udi)."""
    r = get_redis() if r is None else r
    q = f"select udi, {', '.join(FEATURES)} from enriched.machine_features order by udi"
    if limit:
        q += f" limit {int(limit)}"
    n = 0
    with closing(psycopg2.connect(dsn)) as conn, conn.cursor(name="mat") as cur:
        cur.execute(q)
        while True:
            rows = cur.fetchmany(batch)
            if not rows:
                break
            pipe = r.pipeline()
            for row in rows:
                pipe.hset(f"{PREFIX}{row[0]}", mapping={k: float(v) for k, v in zip(FEATURES, row[1:])})
            pipe.execute()
            n += len(rows)
    return n


def get_online_features(udi: int, r=None):
    """Python API чтения онлайн-признаков. None, если объекта нет."""
    r = get_redis() if r is None else r
    d = r.hgetall(f"{PREFIX}{udi}")
    return {k: float(d[k]) for k in FEATURES} if d else None


if __name__ == "__main__":
    print("materialized:", materialize())
