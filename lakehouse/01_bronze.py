# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze
# MAGIC Raw CSV -> Delta. Every column stays a string. Only changes:
# MAGIC column names made Delta-safe (spaces and brackets are not allowed) and
# MAGIC lineage columns `_source_file`, `_ingested_at` added.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
CATALOG = dbutils.widgets.get("catalog")
RAW_DIR = f"/Volumes/{CATALOG}/dataco_bronze/raw"
BRONZE = f"{CATALOG}.dataco_bronze"

# COMMAND ----------

from transforms import to_bronze, to_snake_case

# The file is Latin-1, not UTF-8: reading it as UTF-8 mangles accented
# city and country names. inferSchema=False keeps bronze truly raw.
CSV_OPTIONS = {"header": True, "inferSchema": False, "encoding": "ISO-8859-1"}

# COMMAND ----------

src = f"{RAW_DIR}/DataCoSupplyChainDataset.csv"
raw = spark.read.options(**CSV_OPTIONS).csv(src)
bronze = to_bronze(raw, source_file=src)

(bronze.write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{BRONZE}.supply_chain_raw"))

print(f"rows: {spark.table(f'{BRONZE}.supply_chain_raw').count():,}")  # expect ~180k

# COMMAND ----------

# Column descriptions from Kaggle. Not used by the pipeline, kept for step 4 (RAG).
desc_src = f"{RAW_DIR}/DescriptionDataCoSupplyChain.csv"
desc = spark.read.options(**CSV_OPTIONS).csv(desc_src)
desc = desc.toDF(*[to_snake_case(c) for c in desc.columns])
(desc.write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{BRONZE}.column_descriptions"))
display(desc)
