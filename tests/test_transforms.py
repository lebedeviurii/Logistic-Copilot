import pytest
from pyspark.sql import SparkSession

from transforms import (
    RAW_COLUMNS, late_delivery_kpis, order_level_conflicts, silver_quality_report,
    to_bronze, to_fct_orders, to_silver_order_items, to_silver_orders, to_snake_case,
)


@pytest.fixture(scope="session")
def spark():
    s = (SparkSession.builder.master("local[1]").appName("tests")
         .config("spark.sql.ansi.enabled", "true")  # same as Databricks serverless
         .config("spark.sql.shuffle.partitions", "1")
         .config("spark.ui.enabled", "false")
         .getOrCreate())
    yield s
    s.stop()


def raw_row(**overrides):
    """One CSV row as strings, keyed by original column names."""
    row = {c: "" for c in RAW_COLUMNS}
    row.update({
        "Type": "DEBIT", "Days for shipping (real)": "5",
        "Days for shipment (scheduled)": "4", "Delivery Status": "Late delivery",
        "Late_delivery_risk": "1", "Customer Id": "10", "Customer Segment": "Consumer",
        "Customer Email": "XXXXXXXXX", "Customer Password": "XXXXXXXXX",
        "Market": "Europe", "Order Region": "Western Europe", "Order Country": "Alemania",
        "Order City": "Berlín", "Order Customer Id": "10",
        "order date (DateOrders)": "1/31/2018 22:56", "Order Id": "1",
        "Order Item Id": "100", "Order Item Quantity": "2", "Order Item Total": "50.5",
        "Order Profit Per Order": "5.0", "Order Status": "COMPLETE",
        "shipping date (DateOrders)": "2/5/2018 22:56", "Shipping Mode": "Standard Class",
    })
    unknown = set(overrides) - set(RAW_COLUMNS)
    assert not unknown, f"typo in test column names: {unknown}"
    row.update(overrides)
    return row


def raw_df(spark, rows):
    return spark.createDataFrame([[r[c] for c in RAW_COLUMNS] for r in rows], RAW_COLUMNS)


@pytest.fixture
def sample(spark):
    rows = [
        # order 1: two items, late
        raw_row(),
        raw_row(**{"Order Item Id": "101", "Order Item Total": "49.5"}),
        # exact duplicate of the first item, must be removed
        raw_row(),
        # order 2: on time, First Class
        raw_row(**{"Order Id": "2", "Order Item Id": "200", "Shipping Mode": "First Class",
                   "Delivery Status": "Shipping on time", "Late_delivery_risk": "0",
                   "Days for shipping (real)": "1", "Days for shipment (scheduled)": "1",
                   "order date (DateOrders)": "12/1/2017 0:00"}),
        # order 3: canceled, Standard Class
        raw_row(**{"Order Id": "3", "Order Item Id": "300", "Delivery Status": "Shipping canceled",
                   "Late_delivery_risk": "0", "Days for shipping (real)": "3"}),
    ]
    return raw_df(spark, rows)


def test_snake_case():
    assert to_snake_case("Days for shipping (real)") == "days_for_shipping_real"
    assert to_snake_case("order date (DateOrders)") == "order_date_dateorders"
    assert to_snake_case("Late_delivery_risk") == "late_delivery_risk"


def test_bronze_rejects_missing_columns(spark):
    df = raw_df(spark, [raw_row()]).drop("Shipping Mode")
    with pytest.raises(ValueError, match="Shipping Mode"):
        to_bronze(df, "x.csv")


def test_bronze_keeps_strings_and_adds_lineage(spark, sample):
    b = to_bronze(sample, "x.csv")
    assert {"_source_file", "_ingested_at", "days_for_shipping_real"} <= set(b.columns)
    assert dict(b.dtypes)["order_id"] == "string"


def test_silver_items_types_flags_and_pii(spark, sample):
    items = to_silver_order_items(to_bronze(sample, "x.csv"))
    assert items.count() == 4  # duplicate removed
    assert "customer_email" not in items.columns
    dtypes = dict(items.dtypes)
    assert dtypes["order_ts"] == "timestamp"
    assert dtypes["order_item_total"] == "double"
    first = items.filter("order_item_id = 100").first()
    assert first.is_late is True and first.delay_days == 1
    assert str(first.order_month) == "2018-01-01"
    # midnight written as "0:00" must parse too
    assert items.filter("order_id = 2").first().order_ts is not None


def test_bad_values_become_null_not_crash(spark):
    df = raw_df(spark, [raw_row(**{"Days for shipping (real)": "abc",
                                   "order date (DateOrders)": "not a date"})])
    row = to_silver_order_items(to_bronze(df, "x.csv")).first()
    assert row.days_shipping_real is None and row.order_ts is None


def test_quality_report(spark, sample):
    bronze = to_bronze(sample, "x.csv")
    report = silver_quality_report(bronze, to_silver_order_items(bronze))
    assert report["duplicate_items_removed"] == 1
    assert report["late_flag_mismatch"] == 0
    assert report["null_order_ts"] == 0


def test_orders_grain_and_conflicts(spark, sample):
    items = to_silver_order_items(to_bronze(sample, "x.csv"))
    assert order_level_conflicts(items).count() == 0
    orders = to_silver_orders(items)
    assert orders.count() == 3
    o1 = orders.filter("order_id = 1").first()
    assert o1.item_count == 2 and o1.revenue == 100.0


def test_conflict_detected(spark):
    rows = [raw_row(), raw_row(**{"Order Item Id": "101", "Shipping Mode": "Same Day"})]
    items = to_silver_order_items(to_bronze(raw_df(spark, rows), "x.csv"))
    assert order_level_conflicts(items).count() == 1


def test_kpis_exclude_canceled_from_late_rate(spark, sample):
    orders = to_silver_orders(to_silver_order_items(to_bronze(sample, "x.csv")))
    kpi = {r.shipping_mode: r for r in late_delivery_kpis(orders, ["shipping_mode"]).collect()}
    std = kpi["Standard Class"]
    assert (std.total_orders, std.canceled_orders, std.shipped_orders, std.late_orders) == (2, 1, 1, 1)
    assert std.late_rate == 1.0  # 1 late of 1 shipped, canceled not in denominator
    assert kpi["First Class"].late_rate == 0.0
    assert to_fct_orders(orders).count() == 3
