"""Pure PySpark transformations for the DataCo lakehouse (bronze -> silver -> gold).

No reads or writes happen here: notebooks do the I/O, this module only turns
DataFrames into DataFrames. That keeps the logic testable locally with pytest.
"""
from __future__ import annotations

import re

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# ---------------------------------------------------------------------------
# Source contract
# ---------------------------------------------------------------------------

# Column names exactly as they appear in DataCoSupplyChainDataset.csv.
# If Kaggle ships a changed file, bronze fails loudly instead of silently
# producing half-empty silver tables.
RAW_COLUMNS = [
    "Type", "Days for shipping (real)", "Days for shipment (scheduled)",
    "Benefit per order", "Sales per customer", "Delivery Status",
    "Late_delivery_risk", "Category Id", "Category Name", "Customer City",
    "Customer Country", "Customer Email", "Customer Fname", "Customer Id",
    "Customer Lname", "Customer Password", "Customer Segment", "Customer State",
    "Customer Street", "Customer Zipcode", "Department Id", "Department Name",
    "Latitude", "Longitude", "Market", "Order City", "Order Country",
    "Order Customer Id", "order date (DateOrders)", "Order Id",
    "Order Item Cardprod Id", "Order Item Discount", "Order Item Discount Rate",
    "Order Item Id", "Order Item Product Price", "Order Item Profit Ratio",
    "Order Item Quantity", "Sales", "Order Item Total", "Order Profit Per Order",
    "Order Region", "Order State", "Order Status", "Order Zipcode",
    "Product Card Id", "Product Category Id", "Product Description",
    "Product Image", "Product Name", "Product Price", "Product Status",
    "shipping date (DateOrders)", "Shipping Mode",
]

# Dates look like "1/31/2018 22:56" and "12/1/2017 0:00".
DATE_FORMAT = "M/d/yyyy H:mm"

LATE_STATUS = "Late delivery"
CANCELED_STATUS = "Shipping canceled"


def to_snake_case(name: str) -> str:
    """'Days for shipping (real)' -> 'days_for_shipping_real'."""
    snake = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return re.sub(r"_+", "_", snake)


# ---------------------------------------------------------------------------
# Bronze: raw data, all strings, only technical changes
# ---------------------------------------------------------------------------

def to_bronze(raw: DataFrame, source_file: str) -> DataFrame:
    """Validate the source columns, make names Delta-safe, add lineage columns.

    Values are not touched: every column stays a string, exactly as in the CSV.
    """
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Source file is missing expected columns: {missing}")

    new_names = [to_snake_case(c) for c in raw.columns]
    if len(set(new_names)) != len(new_names):
        raise ValueError(f"Column name collision after snake_case: {new_names}")

    return (
        raw.toDF(*new_names)
        .withColumn("_source_file", F.lit(source_file))
        .withColumn("_ingested_at", F.current_timestamp())
    )


# ---------------------------------------------------------------------------
# Silver: typed, cleaned, no PII, one row per order item
# ---------------------------------------------------------------------------

# Personal or useless columns. Email and password are masked in the source
# anyway, Product Description is empty, Product Image is a URL.
DROP_COLUMNS = [
    "customer_email", "customer_password", "customer_fname", "customer_lname",
    "customer_street", "product_description", "product_image",
    "_source_file", "_ingested_at",
]

RENAMES = {
    "type": "payment_type",
    "days_for_shipping_real": "days_shipping_real",
    "days_for_shipment_scheduled": "days_shipping_scheduled",
    "order_date_dateorders": "order_ts",
    "shipping_date_dateorders": "shipping_ts",
    "order_item_cardprod_id": "order_item_product_id",
}

INT_COLUMNS = [
    "days_shipping_real", "days_shipping_scheduled", "late_delivery_risk",
    "category_id", "customer_id", "department_id", "order_customer_id",
    "order_id", "order_item_product_id", "order_item_id", "order_item_quantity",
    "product_card_id", "product_category_id", "product_status",
]

DOUBLE_COLUMNS = [
    "benefit_per_order", "sales_per_customer", "latitude", "longitude",
    "order_item_discount", "order_item_discount_rate", "order_item_product_price",
    "order_item_profit_ratio", "sales", "order_item_total",
    "order_profit_per_order", "product_price",
]

TIMESTAMP_COLUMNS = ["order_ts", "shipping_ts"]


def to_silver_order_items(bronze: DataFrame) -> DataFrame:
    """Cast types, drop PII, add delivery flags. Grain: one row per order item.

    try_cast / try_to_timestamp return NULL on bad values instead of failing the
    whole job (serverless runs with ANSI mode on). NULLs are then counted by
    silver_quality_report, so bad values are visible, not hidden.
    """
    df = bronze.drop(*[c for c in DROP_COLUMNS if c in bronze.columns])
    for old, new in RENAMES.items():
        df = df.withColumnRenamed(old, new)

    typed = []
    for c in df.columns:
        if c in INT_COLUMNS:
            typed.append(F.expr(f"try_cast(`{c}` AS INT)").alias(c))
        elif c in DOUBLE_COLUMNS:
            typed.append(F.expr(f"try_cast(`{c}` AS DOUBLE)").alias(c))
        elif c in TIMESTAMP_COLUMNS:
            typed.append(F.expr(f"try_to_timestamp(trim(`{c}`), '{DATE_FORMAT}')").alias(c))
        else:
            typed.append(F.trim(F.col(c)).alias(c))
    df = df.select(*typed)

    return (
        df.withColumn("is_late", F.col("delivery_status") == F.lit(LATE_STATUS))
        .withColumn("is_canceled", F.col("delivery_status") == F.lit(CANCELED_STATUS))
        .withColumn("delay_days", F.col("days_shipping_real") - F.col("days_shipping_scheduled"))
        .withColumn("order_date", F.to_date("order_ts"))
        .withColumn("order_month", F.trunc("order_ts", "month"))
        .dropDuplicates(["order_item_id"])
    )


# Attributes that describe the whole order and must not vary between its items.
ORDER_ATTRIBUTES = [
    "order_customer_id", "order_ts", "order_date", "order_month", "shipping_ts",
    "shipping_mode", "delivery_status", "is_late", "is_canceled",
    "late_delivery_risk", "days_shipping_real", "days_shipping_scheduled",
    "delay_days", "market", "order_region", "order_country", "order_state",
    "order_city", "order_status", "customer_segment", "payment_type",
]


def order_level_conflicts(items: DataFrame) -> DataFrame:
    """Orders where an order-level attribute differs between items.

    to_silver_orders assumes this returns zero rows; the notebook asserts it.
    """
    checks = [F.countDistinct(c).alias(c) for c in ORDER_ATTRIBUTES]
    per_order = items.groupBy("order_id").agg(*checks)
    condition = None
    for c in ORDER_ATTRIBUTES:
        cond = F.col(c) > 1
        condition = cond if condition is None else (condition | cond)
    return per_order.filter(condition)


def to_silver_orders(items: DataFrame) -> DataFrame:
    """Collapse items to one row per order.

    Late-delivery KPIs should be counted per order: an order with 5 items is
    one late delivery, not five.
    """
    attrs = [F.min(c).alias(c) for c in ORDER_ATTRIBUTES]
    return items.groupBy("order_id").agg(
        *attrs,
        F.count("*").alias("item_count"),
        F.sum("order_item_quantity").alias("units"),
        F.round(F.sum("order_item_total"), 2).alias("revenue"),
        # Despite the name, Order Profit Per Order is stored per item row.
        F.round(F.sum("order_profit_per_order"), 2).alias("profit"),
    )


def silver_quality_report(bronze: DataFrame, items: DataFrame) -> dict[str, int]:
    """Numbers worth looking at after every run."""
    row = items.agg(
        F.count("*").alias("silver_rows"),
        F.sum(F.col("order_ts").isNull().cast("int")).alias("null_order_ts"),
        F.sum(F.col("shipping_ts").isNull().cast("int")).alias("null_shipping_ts"),
        F.sum(F.col("order_id").isNull().cast("int")).alias("null_order_id"),
        F.sum(F.col("order_item_id").isNull().cast("int")).alias("null_order_item_id"),
        # Does the status text agree with the 0/1 flag?
        F.sum((F.col("is_late") != (F.col("late_delivery_risk") == 1)).cast("int"))
        .alias("late_flag_mismatch"),
        # Does the status text agree with real vs scheduled days?
        F.sum((F.col("is_late") != (F.col("delay_days") > 0)).cast("int"))
        .alias("late_vs_days_mismatch"),
    ).first().asDict()
    row["bronze_rows"] = bronze.count()
    row["duplicate_items_removed"] = row["bronze_rows"] - row["silver_rows"]
    return {k: int(v or 0) for k, v in row.items()}


# ---------------------------------------------------------------------------
# Gold: KPI tables for Power BI and the agent
# ---------------------------------------------------------------------------

def late_delivery_kpis(orders: DataFrame, group_cols: list[str]) -> DataFrame:
    """Late-delivery KPIs per group, at order grain.

    Canceled shipments never shipped, so they are excluded from the late-rate
    denominator and reported separately as canceled_orders.
    """
    is_late = F.col("is_late").cast("int")
    shipped = ~F.col("is_canceled")
    return (
        orders.groupBy(*group_cols)
        .agg(
            F.count("*").alias("total_orders"),
            F.sum(F.col("is_canceled").cast("int")).alias("canceled_orders"),
            F.sum(F.when(shipped, 1).otherwise(0)).alias("shipped_orders"),
            F.sum(F.when(shipped, is_late).otherwise(0)).alias("late_orders"),
            F.avg(F.when(shipped, F.col("delay_days"))).alias("avg_delay_days"),
            F.avg(F.when(shipped, F.col("days_shipping_scheduled"))).alias("avg_scheduled_days"),
            F.avg(F.when(shipped, F.col("days_shipping_real"))).alias("avg_real_days"),
            F.sum("revenue").alias("revenue"),
        )
        .withColumn(
            "late_rate",
            F.when(F.col("shipped_orders") > 0,
                   F.round(F.col("late_orders") / F.col("shipped_orders"), 4)),
        )
        .withColumn("avg_delay_days", F.round("avg_delay_days", 2))
        .withColumn("avg_scheduled_days", F.round("avg_scheduled_days", 2))
        .withColumn("avg_real_days", F.round("avg_real_days", 2))
        .withColumn("revenue", F.round("revenue", 2))
    )


def to_fct_orders(orders: DataFrame) -> DataFrame:
    """Order-level fact table without PII. Gives the agent room for questions
    the three aggregates cannot answer (e.g. a country + mode + quarter combo)."""
    return orders.select(
        "order_id", "order_date", "order_month", "shipping_mode", "delivery_status",
        "is_late", "is_canceled", "days_shipping_scheduled", "days_shipping_real",
        "delay_days", "market", "order_region", "order_country", "order_city",
        "customer_segment", "payment_type", "order_status", "item_count", "units",
        "revenue", "profit",
    )


# Comments go into Unity Catalog. Later they become the RAG corpus (step 4) and
# help the agent pick the right column even before RAG exists.
GOLD_TABLE_COMMENTS = {
    "kpi_late_by_shipping_mode": "Late-delivery KPIs per shipping mode, order grain, all dates.",
    "kpi_late_by_region": "Late-delivery KPIs per market and order region, order grain.",
    "kpi_late_by_month": "Late-delivery KPIs per calendar month of order date, order grain.",
    "fct_orders": "One row per order (not per item). No customer PII.",
}

GOLD_COLUMN_COMMENTS = {
    "total_orders": "All orders in the group, including canceled.",
    "canceled_orders": "Orders with delivery_status = 'Shipping canceled'.",
    "shipped_orders": "total_orders minus canceled_orders. Denominator of late_rate.",
    "late_orders": "Shipped orders with delivery_status = 'Late delivery'.",
    "late_rate": "late_orders / shipped_orders, 0..1. Canceled orders excluded.",
    "avg_delay_days": "Average of real minus scheduled shipping days, shipped orders only. Negative = early.",
    "avg_scheduled_days": "Average scheduled shipping days, shipped orders only.",
    "avg_real_days": "Average real shipping days, shipped orders only.",
    "revenue": "Sum of Order Item Total (after discount), in source currency (USD).",
    "shipping_mode": "Standard Class, Second Class, First Class or Same Day.",
    "market": "Sales market: Africa, Europe, LATAM, Pacific Asia, USCA.",
    "order_region": "Geographic region of the order destination, e.g. Western Europe.",
    "order_country": "Destination country. Names are in Spanish in the source, e.g. Alemania = Germany.",
    "order_month": "First day of the month of the order date.",
    "is_late": "True if delivery_status = 'Late delivery'.",
    "is_canceled": "True if delivery_status = 'Shipping canceled'.",
    "delay_days": "Real minus scheduled shipping days. Negative = early.",
}
