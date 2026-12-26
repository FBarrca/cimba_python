-- FreshRetailNet-50K, Dingdong-Inc (CC BY 4.0).
-- https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/tree/c374e85975c82816c495acfa904cc55ab14a47d3/data
-- Run with DuckDB from the directory containing train.parquet and eval.parquet.
-- Lists are one-based. Element 14 is the 13:00 to 14:00 stock flag.
SET VARIABLE end_hour = 18;
WITH available AS (
    SELECT store_id, product_id, dt, split,
           list_sum(hours_stock_status[15:getvariable('end_hour')]) > 0 AS shortage,
           hours_stock_status[15] = 0 AS clear_first_hour,
           list_sum(hours_sale[7:14]) AS morning_sales
    FROM (
        SELECT *, 'history' AS split FROM 'train.parquet'
        UNION ALL
        SELECT *, 'test' AS split FROM 'eval.parquet'
    )
    WHERE hours_stock_status[14] = 0
), history AS (
    SELECT store_id, product_id, avg(shortage::INT) AS risk
    FROM available WHERE split = 'history'
    GROUP BY store_id, product_id
), ranked AS (
    SELECT dt, store_id, product_id, shortage, clear_first_hour, risk,
           row_number() OVER (PARTITION BY dt, store_id
               ORDER BY risk DESC NULLS LAST, product_id) AS by_risk,
           row_number() OVER (PARTITION BY dt, store_id
               ORDER BY morning_sales DESC, product_id) AS by_sales
    FROM available LEFT JOIN history USING (store_id, product_id)
    WHERE split = 'test'
)
SELECT dt, count(*) AS eligible, count(*) FILTER (WHERE shortage) AS shortages,
       count(*) FILTER (WHERE by_risk <= 5) AS checks,
       count(*) FILTER (WHERE by_risk <= 5 AND shortage) AS risk_hits,
       count(*) FILTER (WHERE by_sales <= 5 AND shortage) AS sales_hits,
       count(*) FILTER (WHERE by_risk <= 5 AND shortage AND clear_first_hour) AS risk_later,
       count(*) FILTER (WHERE by_sales <= 5 AND shortage AND clear_first_hour) AS sales_later,
       count(*) FILTER (WHERE risk IS NULL) AS missing_history
FROM ranked
GROUP BY GROUPING SETS ((dt), ())
ORDER BY dt;
