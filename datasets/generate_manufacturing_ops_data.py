"""
Manufacturing operations demo database generator.
Creates a relational SQLite source with plant -> work order -> event and supplier -> part dependencies.
"""

import logging
import random
from datetime import timedelta
from pathlib import Path

import pandas as pd
from faker import Faker
from sqlalchemy import create_engine, text

fake = Faker("en_US")
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DB_PATH = Path("datasets/manufacturing_ops.db")
DDL_PATH = Path("datasets/ddl/manufacturing_ops_domain.sql")


def setup_database():
    if DB_PATH.exists():
        DB_PATH.unlink()

    engine = create_engine(f"sqlite:///{DB_PATH}")
    statements = [stmt.strip() for stmt in DDL_PATH.read_text().split(";") if stmt.strip()]
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    return engine


def build_plants(count: int = 14) -> pd.DataFrame:
    regions = ["NA", "EMEA", "APAC", "LATAM"]
    statuses = ["ACTIVE", "MAINT", "RAMPING"]
    rows = []
    for plant_id in range(1, count + 1):
        created_at = fake.date_between(start_date="-8y", end_date="-180d")
        rows.append({
            "MF_PLANT_ID": plant_id,
            "PLANT_CODE": f"PLT-{plant_id:03d}",
            "PLANT_NAME": f"{fake.city()} Manufacturing Plant",
            "REGION_CD": random.choice(regions),
            "PLANT_STATUS_CD": random.choices(statuses, weights=[0.78, 0.11, 0.11])[0],
            "PLANT_CREATED_AT": created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return pd.DataFrame(rows)


def build_suppliers(count: int = 110) -> pd.DataFrame:
    tiers = ["T1", "T2", "T3"]
    rows = []
    for supplier_id in range(1, count + 1):
        created_at = fake.date_between(start_date="-7y", end_date="-90d")
        rows.append({
            "MF_SUPPLIER_ID": supplier_id,
            "SUPPLIER_CODE": f"SUP-{supplier_id:05d}",
            "SUPPLIER_NAME": f"{fake.company()} Components",
            "SUPPLIER_CITY": fake.city(),
            "SUPPLIER_TIER_CD": random.choices(tiers, weights=[0.42, 0.38, 0.20])[0],
            "ACTIVE_FLG": random.choices(["Y", "N"], weights=[0.93, 0.07])[0],
            "SUPPLIER_CREATED_AT": created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return pd.DataFrame(rows)


def build_parts(suppliers: pd.DataFrame, count: int = 650) -> pd.DataFrame:
    categories = ["MOTOR", "BOARD", "SENSOR", "FRAME", "CABLE", "BATTERY", "HOUSING"]
    supplier_ids = suppliers["MF_SUPPLIER_ID"].tolist()
    rows = []
    for part_id in range(1, count + 1):
        rows.append({
            "MF_PART_ID": part_id,
            "MF_SUPPLIER_ID": random.choice(supplier_ids),
            "PART_NO": f"PART-{part_id:06d}",
            "PART_DESC": f"{random.choice(['High Torque', 'Precision', 'Industrial', 'Compact'])} {random.choice(categories)}",
            "PART_CATEGORY_CD": random.choice(categories),
            "UNIT_COST_AMT": round(random.uniform(4, 950), 2),
            "LEAD_TIME_DAYS": random.randint(3, 45),
        })
    return pd.DataFrame(rows)


def build_work_orders(plants: pd.DataFrame, count: int = 3200) -> pd.DataFrame:
    statuses = ["PLANNED", "IN_PROGRESS", "COMPLETE", "HOLD", "SCRAPPED"]
    products = ["PUMP-A", "ROUTER-X", "MODEM-Z", "SENSOR-K", "CABINET-P"]
    plant_ids = plants["MF_PLANT_ID"].tolist()
    rows = []
    for work_order_id in range(1, count + 1):
        start = fake.date_time_between(start_date="-220d", end_date="-1d")
        status = random.choices(statuses, weights=[0.18, 0.22, 0.48, 0.05, 0.07])[0]
        end = start + timedelta(hours=random.randint(8, 120)) if status in {"COMPLETE", "SCRAPPED"} else None
        planned_qty = random.randint(10, 800)
        scrap_qty = random.randint(0, max(1, int(planned_qty * 0.12)))
        rows.append({
            "MF_WORK_ORDER_ID": work_order_id,
            "MF_PLANT_ID": random.choice(plant_ids),
            "WORK_ORDER_NO": f"WO-{2026}{work_order_id:06d}",
            "PRODUCT_CODE": random.choice(products),
            "ORDER_STATUS_CD": status,
            "SCHEDULED_START_TS": start.strftime("%Y-%m-%d %H:%M:%S"),
            "SCHEDULED_END_TS": end.strftime("%Y-%m-%d %H:%M:%S") if end else None,
            "PLANNED_QTY": planned_qty,
            "SCRAP_QTY": scrap_qty,
        })
    return pd.DataFrame(rows)


def build_events(work_orders: pd.DataFrame, parts: pd.DataFrame, count: int = 14000) -> pd.DataFrame:
    event_types = ["ISSUE", "CONSUME", "RETURN", "SCRAP", "ADJUST"]
    event_statuses = ["POSTED", "PENDING", "REVIEW"]
    work_order_ids = work_orders["MF_WORK_ORDER_ID"].tolist()
    part_ids = parts["MF_PART_ID"].tolist()
    rows = []
    for event_id in range(1, count + 1):
        ts = fake.date_time_between(start_date="-180d", end_date="now")
        rows.append({
            "MF_WORK_ORDER_EVENT_ID": event_id,
            "MF_WORK_ORDER_ID": random.choice(work_order_ids),
            "MF_PART_ID": random.choice(part_ids),
            "EVENT_TS": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "EVENT_TYPE_CD": random.choice(event_types),
            "CONSUMED_QTY": random.randint(-4, 80),
            "EVENT_STATUS_CD": random.choices(event_statuses, weights=[0.87, 0.09, 0.04])[0],
        })
    return pd.DataFrame(rows)


def main():
    logger.info("Creating manufacturing operations database at %s", DB_PATH)
    engine = setup_database()
    plants = build_plants()
    suppliers = build_suppliers()
    parts = build_parts(suppliers)
    work_orders = build_work_orders(plants)
    events = build_events(work_orders, parts)

    plants.to_sql("MF_PLANT", engine, if_exists="append", index=False)
    suppliers.to_sql("MF_SUPPLIER", engine, if_exists="append", index=False)
    parts.to_sql("MF_PART", engine, if_exists="append", index=False)
    work_orders.to_sql("MF_WORK_ORDER", engine, if_exists="append", index=False)
    events.to_sql("MF_WORK_ORDER_EVENT", engine, if_exists="append", index=False)

    logger.info(
        "Manufacturing ops DB created with %s plants, %s suppliers, %s parts, %s work orders, %s events",
        len(plants), len(suppliers), len(parts), len(work_orders), len(events),
    )


if __name__ == "__main__":
    main()
