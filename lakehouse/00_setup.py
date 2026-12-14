# Databricks notebook source
# MAGIC %md
# MAGIC # 00 Setup
# MAGIC Creates one schema per layer and a volume for raw files.
# MAGIC After this runs, upload `DataCoSupplyChainDataset.csv` and
# MAGIC `DescriptionDataCoSupplyChain.csv` to the `raw` volume
# MAGIC (Catalog > workspace > dataco_bronze > raw > Upload to this volume).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
CATALOG = dbutils.widgets.get("catalog")

# COMMAND ----------

for layer in ["bronze", "silver", "gold"]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.dataco_{layer}")

spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.dataco_bronze.raw")

display(spark.sql(f"SHOW SCHEMAS IN {CATALOG} LIKE 'dataco_*'"))
