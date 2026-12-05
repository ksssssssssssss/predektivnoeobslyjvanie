"""ETL: CSV -> raw -> cleaned -> features -> enriched (PostgreSQL)."""
import os
from contextlib import closing
from pathlib import Path
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

DSN = os.getenv("PG_DSN", "host=/tmp user=postgres dbname=pm")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "raw", "predictive_maintenance.csv")
COLS = ["udi", "product_id", "type", "air_temp_k", "process_temp_k",
        "rot_speed_rpm", "torque_nm", "tool_wear_min", "target", "failure_type"]
CSV_HEADERS = ["UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
               "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Target", "Failure Type"]


def load_raw(conn):
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    if list(df.columns) != CSV_HEADERS or df.empty:
        raise ValueError("Ожидается непустой CSV с исходной схемой проекта")
    df.columns = COLS
    rows = df.astype(object).where(df.notna(), None).itertuples(index=False, name=None)
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(601)")
        cur.execute((Path(ROOT) / "sql/schema.sql").read_text(encoding="utf-8"))
        cur.execute("TRUNCATE raw.machine_data")
        execute_values(cur, f"INSERT INTO raw.machine_data ({','.join(COLS)}) VALUES %s",
                       list(rows))
    return len(df)


def build_layers(conn):
    with conn.cursor() as cur:
        cur.execute((Path(ROOT) / "sql/layers.sql").read_text(encoding="utf-8"))


def main():
    with closing(psycopg2.connect(DSN)) as conn, conn:
        print("raw rows:", load_raw(conn))
        build_layers(conn)
        with conn.cursor() as cur:
            for t in ["raw.machine_data", "cleaned.machine_data", "cleaned.rejected_rows",
                      "features.machine_features", "enriched.machine_features"]:
                cur.execute(f"select count(*) from {t}")
                print(t, cur.fetchone()[0])


if __name__ == "__main__":
    main()
