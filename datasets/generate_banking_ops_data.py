"""
Banking operations demo database generator.
Creates a relational SQLite source with customer -> account -> card -> transaction -> fraud case flow.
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

DB_PATH = Path("datasets/banking_ops.db")
DDL_PATH = Path("datasets/ddl/banking_ops_domain.sql")


def setup_database():
    if DB_PATH.exists():
        DB_PATH.unlink()

    engine = create_engine(f"sqlite:///{DB_PATH}")
    statements = [stmt.strip() for stmt in DDL_PATH.read_text().split(";") if stmt.strip()]
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    return engine


def build_customers(count: int = 1500) -> pd.DataFrame:
    segments = ["MASS", "AFFLUENT", "PRIVATE", "SMB"]
    rows = []
    for customer_id in range(1, count + 1):
        created_at = fake.date_between(start_date="-5y", end_date="-30d")
        rows.append({
            "BK_CUSTOMER_ID": customer_id,
            "CUSTOMER_NO": f"CUST-{customer_id:08d}",
            "CUSTOMER_NAME": fake.name(),
            "CUSTOMER_EMAIL": fake.email(),
            "CUSTOMER_CITY": fake.city(),
            "CUSTOMER_SEGMENT": random.choices(segments, weights=[0.62, 0.21, 0.05, 0.12])[0],
            "KYC_STATUS_CD": random.choices(["VERIFIED", "REVIEW", "PENDING"], weights=[0.88, 0.05, 0.07])[0],
            "CUSTOMER_CREATED_AT": created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return pd.DataFrame(rows)


def build_accounts(customers: pd.DataFrame, count: int = 2400) -> pd.DataFrame:
    account_types = ["CHECKING", "SAVINGS", "CREDIT", "BUSINESS"]
    statuses = ["ACTIVE", "DORMANT", "FROZEN", "CLOSED"]
    customer_ids = customers["BK_CUSTOMER_ID"].tolist()
    rows = []
    for account_id in range(1, count + 1):
        open_date = fake.date_between(start_date="-6y", end_date="-20d")
        status = random.choices(statuses, weights=[0.79, 0.09, 0.05, 0.07])[0]
        close_date = open_date + timedelta(days=random.randint(60, 900)) if status == "CLOSED" else None
        rows.append({
            "BK_ACCOUNT_ID": account_id,
            "BK_CUSTOMER_ID": random.choice(customer_ids),
            "ACCOUNT_NO": f"AC-{fake.numerify('##########')}",
            "ACCOUNT_TYPE_CD": random.choice(account_types),
            "ACCOUNT_STATUS_CD": status,
            "OPEN_DATE": open_date.isoformat(),
            "CLOSE_DATE": close_date.isoformat() if close_date else None,
            "CURRENT_BAL_AMT": round(random.uniform(-2500, 25000), 2),
            "OVERDRAFT_LIMIT_AMT": round(random.choice([0, 0, 500, 1000, 2500]), 2),
        })
    return pd.DataFrame(rows)


def build_cards(accounts: pd.DataFrame, count: int = 2800) -> pd.DataFrame:
    card_types = ["DEBIT", "CREDIT", "VIRTUAL"]
    statuses = ["ACTIVE", "BLOCKED", "EXPIRED", "REISSUED"]
    account_ids = accounts["BK_ACCOUNT_ID"].tolist()
    rows = []
    for card_id in range(1, count + 1):
        issue_date = fake.date_between(start_date="-4y", end_date="-30d")
        expiry_date = issue_date + timedelta(days=365 * random.randint(2, 5))
        rows.append({
            "BK_CARD_ID": card_id,
            "BK_ACCOUNT_ID": random.choice(account_ids),
            "CARD_LAST4": fake.numerify("####"),
            "CARD_TYPE_CD": random.choice(card_types),
            "CARD_STATUS_CD": random.choices(statuses, weights=[0.78, 0.06, 0.11, 0.05])[0],
            "ISSUE_DATE": issue_date.isoformat(),
            "EXPIRY_DATE": expiry_date.isoformat(),
        })
    return pd.DataFrame(rows)


def build_transactions(accounts: pd.DataFrame, cards: pd.DataFrame, count: int = 18000) -> tuple[pd.DataFrame, pd.DataFrame]:
    txn_types = ["PURCHASE", "ATM", "ACH", "TRANSFER", "FEE", "REFUND"]
    channels = ["POS", "ONLINE", "ATM", "BRANCH", "API"]
    decline_reasons = [None, None, None, "INS_FUNDS", "FRAUD_BLOCK", "LIMIT_EXCEEDED", "CARD_EXPIRED"]
    case_statuses = ["OPEN", "INVESTIGATING", "CONFIRMED", "CLOSED"]
    case_reasons = ["STOLEN_CARD", "ACCOUNT_TAKEOVER", "VELOCITY", "GEO_MISMATCH", "FRIENDLY_FRAUD"]

    card_ids = cards["BK_CARD_ID"].tolist()
    account_ids = accounts["BK_ACCOUNT_ID"].tolist()
    txn_rows = []
    fraud_rows = []
    fraud_case_id = 1

    for txn_id in range(1, count + 1):
        account_id = random.choice(account_ids)
        maybe_card = random.choice(card_ids) if random.random() < 0.74 else None
        ts = fake.date_time_between(start_date="-240d", end_date="now")
        decline = random.choice(decline_reasons)
        amount = round(random.uniform(5, 4200), 2)
        txn_rows.append({
            "BK_TRANSACTION_ID": txn_id,
            "BK_ACCOUNT_ID": account_id,
            "BK_CARD_ID": maybe_card,
            "TXN_REF_NO": f"TXN-{2026}{txn_id:08d}",
            "TXN_TS": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "TXN_TYPE_CD": random.choice(txn_types),
            "TXN_CHANNEL_CD": random.choice(channels),
            "TXN_AMT": amount,
            "MERCHANT_CITY": fake.city() if random.random() < 0.7 else None,
            "DECLINE_REASON_CD": decline,
        })
        if random.random() < 0.035:
            resolution_ts = ts + timedelta(hours=random.randint(2, 96))
            fraud_rows.append({
                "BK_FRAUD_CASE_ID": fraud_case_id,
                "BK_TRANSACTION_ID": txn_id,
                "CASE_NO": f"FRAUD-{fraud_case_id:06d}",
                "CASE_STATUS_CD": random.choice(case_statuses),
                "RISK_SCORE": round(random.uniform(0.45, 0.99), 4),
                "ALERT_TS": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "RESOLUTION_TS": resolution_ts.strftime("%Y-%m-%d %H:%M:%S") if random.random() < 0.6 else None,
                "CASE_REASON_CD": random.choice(case_reasons),
            })
            fraud_case_id += 1

    return pd.DataFrame(txn_rows), pd.DataFrame(fraud_rows)


def main():
    logger.info("Creating banking operations database at %s", DB_PATH)
    engine = setup_database()
    customers = build_customers()
    accounts = build_accounts(customers)
    cards = build_cards(accounts)
    transactions, fraud_cases = build_transactions(accounts, cards)

    customers.to_sql("BK_CUSTOMER", engine, if_exists="append", index=False)
    accounts.to_sql("BK_ACCOUNT", engine, if_exists="append", index=False)
    cards.to_sql("BK_CARD", engine, if_exists="append", index=False)
    transactions.to_sql("BK_TRANSACTION", engine, if_exists="append", index=False)
    fraud_cases.to_sql("BK_FRAUD_CASE", engine, if_exists="append", index=False)

    logger.info(
        "Banking ops DB created with %s customers, %s accounts, %s cards, %s transactions, %s fraud cases",
        len(customers), len(accounts), len(cards), len(transactions), len(fraud_cases),
    )


if __name__ == "__main__":
    main()
