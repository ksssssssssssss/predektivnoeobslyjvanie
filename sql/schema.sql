-- Логические слои данных в PostgreSQL
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;

CREATE TABLE IF NOT EXISTS enriched.predictions (
    udi INTEGER PRIMARY KEY,
    failure_probability DOUBLE PRECISION,
    failure_predicted BOOLEAN,
    scored_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS raw.machine_data (
    udi            INTEGER,
    product_id     TEXT,
    type           TEXT,
    air_temp_k     DOUBLE PRECISION,
    process_temp_k DOUBLE PRECISION,
    rot_speed_rpm  DOUBLE PRECISION,
    torque_nm      DOUBLE PRECISION,
    tool_wear_min  DOUBLE PRECISION,
    target         INTEGER,
    failure_type   TEXT,
    loaded_at      TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cleaned.machine_data (
    udi            INTEGER PRIMARY KEY,
    product_id     TEXT NOT NULL,
    type           CHAR(1) NOT NULL CHECK (type IN ('L','M','H')),
    air_temp_k     DOUBLE PRECISION NOT NULL,
    process_temp_k DOUBLE PRECISION NOT NULL,
    rot_speed_rpm  DOUBLE PRECISION NOT NULL,
    torque_nm      DOUBLE PRECISION NOT NULL,
    tool_wear_min  DOUBLE PRECISION NOT NULL,
    target         SMALLINT NOT NULL,
    failure_type   TEXT NOT NULL
);

-- строки с противоречивой меткой (Target не согласуется с Failure Type)
CREATE TABLE IF NOT EXISTS cleaned.rejected_rows (LIKE cleaned.machine_data, reason TEXT);

CREATE TABLE IF NOT EXISTS features.machine_features (
    udi            INTEGER PRIMARY KEY,
    type_ord       SMALLINT,          -- L=0, M=1, H=2
    air_temp_k     DOUBLE PRECISION,
    process_temp_k DOUBLE PRECISION,
    rot_speed_rpm  DOUBLE PRECISION,
    torque_nm      DOUBLE PRECISION,
    tool_wear_min  DOUBLE PRECISION,
    temp_diff_k    DOUBLE PRECISION,  -- process - air
    power_w        DOUBLE PRECISION,  -- torque * omega
    wear_torque    DOUBLE PRECISION,  -- tool_wear * torque (перегрузка)
    target         SMALLINT
);

CREATE TABLE IF NOT EXISTS enriched.machine_features (
    udi            INTEGER PRIMARY KEY,
    type_ord       SMALLINT,
    air_temp_k     DOUBLE PRECISION,
    process_temp_k DOUBLE PRECISION,
    rot_speed_rpm  DOUBLE PRECISION,
    torque_nm      DOUBLE PRECISION,
    tool_wear_min  DOUBLE PRECISION,
    temp_diff_k    DOUBLE PRECISION,
    power_w        DOUBLE PRECISION,
    wear_torque    DOUBLE PRECISION,
    low_diff_low_rpm SMALLINT,        -- признак риска теплоотвода
    power_out_of_range SMALLINT,      -- мощность вне 3500..9000 Вт
    high_wear      SMALLINT,          -- износ >= 200 мин
    target         SMALLINT
);
