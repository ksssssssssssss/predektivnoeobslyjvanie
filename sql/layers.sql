-- Cleaned: типы, дубликаты, отбраковка строк с противоречивой меткой
TRUNCATE cleaned.machine_data; TRUNCATE cleaned.rejected_rows;
CREATE TEMP TABLE _dedup ON COMMIT DROP AS
SELECT DISTINCT ON (udi) udi, product_id, type, air_temp_k, process_temp_k, rot_speed_rpm,
       torque_nm, tool_wear_min, target, failure_type
FROM raw.machine_data
WHERE air_temp_k IS NOT NULL AND process_temp_k IS NOT NULL
  AND rot_speed_rpm > 0 AND torque_nm >= 0 AND tool_wear_min >= 0
  AND udi IS NOT NULL AND product_id IS NOT NULL AND type IN ('L','M','H')
  AND target IN (0,1) AND failure_type IS NOT NULL
ORDER BY udi, loaded_at DESC;

INSERT INTO cleaned.rejected_rows
SELECT *, CASE WHEN target = 1 THEN 'Target=1, но Failure Type = No Failure'
               ELSE 'Target=0, но указан тип отказа' END
FROM _dedup
WHERE (target = 1 AND failure_type = 'No Failure')
   OR (target = 0 AND failure_type <> 'No Failure');

INSERT INTO cleaned.machine_data
SELECT * FROM _dedup d
WHERE NOT EXISTS (SELECT 1 FROM cleaned.rejected_rows r WHERE r.udi = d.udi);

-- Features: функция заполнения исторических данных (backfill)
CREATE OR REPLACE FUNCTION features.backfill_features(from_udi INT, to_udi INT)
RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE n INTEGER;
BEGIN
  INSERT INTO features.machine_features
  SELECT udi,
         CASE type WHEN 'L' THEN 0 WHEN 'M' THEN 1 ELSE 2 END,
         air_temp_k, process_temp_k, rot_speed_rpm, torque_nm, tool_wear_min,
         process_temp_k - air_temp_k,
         torque_nm * rot_speed_rpm * 2 * pi() / 60,
         tool_wear_min * torque_nm,
         target
  FROM cleaned.machine_data
  WHERE udi BETWEEN from_udi AND to_udi
  ON CONFLICT (udi) DO UPDATE SET
     type_ord=EXCLUDED.type_ord, air_temp_k=EXCLUDED.air_temp_k,
     process_temp_k=EXCLUDED.process_temp_k, rot_speed_rpm=EXCLUDED.rot_speed_rpm,
     torque_nm=EXCLUDED.torque_nm, tool_wear_min=EXCLUDED.tool_wear_min,
     temp_diff_k=EXCLUDED.temp_diff_k,
     power_w=EXCLUDED.power_w, wear_torque=EXCLUDED.wear_torque,
     target=EXCLUDED.target;
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$;
TRUNCATE features.machine_features;
SELECT features.backfill_features(min(udi), max(udi)) FROM cleaned.machine_data;

-- Enriched: бизнес-флаги по физике отказов
TRUNCATE enriched.machine_features;
INSERT INTO enriched.machine_features
SELECT udi, type_ord, air_temp_k, process_temp_k, rot_speed_rpm, torque_nm,
       tool_wear_min, temp_diff_k, power_w, wear_torque,
       (temp_diff_k < 8.6 AND rot_speed_rpm < 1380)::int,
       (power_w < 3500 OR power_w > 9000)::int,
       (tool_wear_min >= 200)::int,
       target
FROM features.machine_features;
