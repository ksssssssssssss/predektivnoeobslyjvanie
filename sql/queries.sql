-- Доля отказов по типу продукта
SELECT type, count(*) n, round(avg(target)*100,2) failure_pct
FROM cleaned.machine_data GROUP BY type ORDER BY type;
-- Распределение типов отказов
SELECT failure_type, count(*) FROM cleaned.machine_data WHERE target = 1 GROUP BY 1 ORDER BY 2 DESC;
-- Отказы в зависимости от износа инструмента
SELECT width_bucket(tool_wear_min,0,260,5) bucket, count(*), round(avg(target)*100,2) failure_pct
FROM cleaned.machine_data GROUP BY 1 ORDER BY 1;
