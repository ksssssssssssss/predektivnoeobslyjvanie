"""Веб-извлечение справочника датчиков из таблицы UCI."""
import argparse
import os
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE = "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
SENSORS = {
    "air temperature": "air_temp_k",
    "process temperature": "process_temp_k",
    "rotational speed": "rot_speed_rpm",
    "torque": "torque_nm",
    "tool wear": "tool_wear_min",
}


class TableRows(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def parse_catalog(html):
    parser = TableRows()
    parser.feed(html)
    result = {}
    for row in parser.rows:
        if len(row) < 5 or row[0].casefold() not in SENSORS or row[1].casefold() != "feature":
            continue
        name, _, data_type, _, unit, *_ = row
        key = SENSORS[name.casefold()]
        if not unit or not data_type or key in result:
            raise ValueError(f"Неоднозначная строка справочника UCI: {name}")
        result[key] = (name, data_type, unit)
    if set(result) != set(SENSORS.values()):
        missing = sorted(set(SENSORS.values()) - set(result))
        raise ValueError(f"В таблице UCI отсутствуют поля: {', '.join(missing)}")
    return result


def import_catalog(catalog):
    import psycopg2
    from contextlib import closing
    from psycopg2.extras import execute_values

    with closing(psycopg2.connect(os.environ["PG_DSN"])) as conn, conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS enriched.sensor_catalog (
            feature_name text PRIMARY KEY, source_label text NOT NULL,
            data_type text NOT NULL, unit text NOT NULL, source_url text NOT NULL,
            retrieved_at timestamptz NOT NULL DEFAULT now())""")
        execute_values(cur, """INSERT INTO enriched.sensor_catalog
            (feature_name, source_label, data_type, unit, source_url) VALUES %s
            ON CONFLICT (feature_name) DO UPDATE SET source_label=EXCLUDED.source_label,
            data_type=EXCLUDED.data_type, unit=EXCLUDED.unit,
            source_url=EXCLUDED.source_url, retrieved_at=now()""",
            [(key, *row, SOURCE) for key, row in catalog.items()])
        cur.execute("""CREATE OR REPLACE VIEW enriched.sensor_readings_with_units AS
            SELECT e.udi, v.feature_name, v.reading, c.unit, c.source_label, c.source_url
            FROM enriched.machine_features e
            CROSS JOIN LATERAL (VALUES ('air_temp_k', e.air_temp_k),
                ('process_temp_k', e.process_temp_k), ('rot_speed_rpm', e.rot_speed_rpm),
                ('torque_nm', e.torque_nm), ('tool_wear_min', e.tool_wear_min)
            ) AS v(feature_name, reading)
            JOIN enriched.sensor_catalog c USING (feature_name)""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Сохранённая официальная страница UCI")
    args = parser.parse_args()
    if args.html:
        html = args.html.read_text(encoding="utf-8")
    else:
        request = Request(SOURCE, headers={"User-Agent": "AI4I-education-catalog/1.0"})
        with urlopen(request, timeout=15) as page:
            html = page.read(4_000_000).decode("utf-8")
    catalog = parse_catalog(html)
    import_catalog(catalog)
    print(f"Imported sensor reference entries: {len(catalog)}")


if __name__ == "__main__":
    main()

