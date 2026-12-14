# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Gold
# MAGIC Three KPI tables + an order-level fact table. Power BI and the agent
# MAGIC read only from this schema. Comments are written into Unity Catalog.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
CATALOG = dbutils.widgets.get("catalog")
SILVER = f"{CATALOG}.dataco_silver"
GOLD = f"{CATALOG}.dataco_gold"

# COMMAND ----------

from transforms import (
    GOLD_COLUMN_COMMENTS, GOLD_TABLE_COMMENTS,
    late_delivery_kpis, to_fct_orders,
)

orders = spark.table(f"{SILVER}.orders")

tables = {
    "kpi_late_by_shipping_mode": late_delivery_kpis(orders, ["shipping_mode"]),
    "kpi_late_by_region": late_delivery_kpis(orders, ["market", "order_region"]),
    "kpi_late_by_month": late_delivery_kpis(orders, ["order_month"]),
    "fct_orders": to_fct_orders(orders),
}

for name, df in tables.items():
    (df.write.mode("overwrite").option("overwriteSchema", "true")
        .saveAsTable(f"{GOLD}.{name}"))

# COMMAND ----------

def sql_str(text: str) -> str:
    return "'" + text.replace("'", "\\'") + "'"

for name in tables:
    full = f"{GOLD}.{name}"
    spark.sql(f"COMMENT ON TABLE {full} IS {sql_str(GOLD_TABLE_COMMENTS[name])}")
    for col in spark.table(full).columns:
        if col in GOLD_COLUMN_COMMENTS:
            spark.sql(f"ALTER TABLE {full} ALTER COLUMN {col} COMMENT {sql_str(GOLD_COLUMN_COMMENTS[col])}")

# COMMAND ----------

# Sanity check: shipped orders must add up to the same total in every KPI table.
totals = {
    name: spark.table(f"{GOLD}.{name}").agg({"shipped_orders": "sum"}).first()[0]
    for name in tables if name.startswith("kpi_")
}
print(totals)
assert len(set(totals.values())) == 1, "KPI tables disagree on total shipped orders"

# COMMAND ----------

display(spark.table(f"{GOLD}.kpi_late_by_shipping_mode").orderBy("late_rate", ascending=False))
