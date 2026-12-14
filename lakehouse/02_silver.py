# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Silver
# MAGIC - `order_items`: typed, no PII, one row per order item (the grain of the CSV)
# MAGIC - `orders`: one row per order. KPIs are counted here.
# MAGIC
# MAGIC The notebook stops if a check that the gold layer depends on fails.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
CATALOG = dbutils.widgets.get("catalog")
BRONZE = f"{CATALOG}.dataco_bronze"
SILVER = f"{CATALOG}.dataco_silver"

# COMMAND ----------

from transforms import (
    order_level_conflicts, silver_quality_report,
    to_silver_order_items, to_silver_orders,
)

bronze = spark.table(f"{BRONZE}.supply_chain_raw")
items = to_silver_order_items(bronze)

# COMMAND ----------

report = silver_quality_report(bronze, items)
for k, v in report.items():
    print(f"{k:28} {v:>10,}")

# Hard stops: without these columns the gold layer is wrong.
assert report["null_order_id"] == 0, "order_id has NULLs"
assert report["null_order_item_id"] == 0, "order_item_id has NULLs"
assert report["null_order_ts"] == 0, "order dates failed to parse, check DATE_FORMAT"
# late_flag_mismatch and late_vs_days_mismatch are printed, not asserted:
# if they are not 0, that is a finding for the README, not a bug.

# COMMAND ----------

conflicts = order_level_conflicts(items)
n_conflicts = conflicts.count()
print(f"orders with conflicting order-level attributes: {n_conflicts}")
if n_conflicts:
    display(conflicts.limit(20))
assert n_conflicts == 0, "Order-level attributes differ between items, to_silver_orders is not safe"

# COMMAND ----------

(items.write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.order_items"))

orders = to_silver_orders(spark.table(f"{SILVER}.order_items"))
(orders.write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{SILVER}.orders"))

print(f"order_items: {spark.table(f'{SILVER}.order_items').count():,}")
print(f"orders:      {spark.table(f'{SILVER}.orders').count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Look at the data before building gold
# MAGIC Order volume per month. Check the first and last months: partial months
# MAGIC and sudden drops change how the monthly late rate should be read.

# COMMAND ----------

display(spark.sql(f"""
    SELECT order_month, COUNT(*) AS orders
    FROM {SILVER}.orders
    GROUP BY order_month
    ORDER BY order_month
"""))
