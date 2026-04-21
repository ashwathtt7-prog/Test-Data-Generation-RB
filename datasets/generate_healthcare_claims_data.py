"""
Healthcare claims demo database generator.
Creates a relational SQLite source with patient -> encounter -> claim -> claim line flow.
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

DB_PATH = Path("datasets/healthcare_claims.db")
DDL_PATH = Path("datasets/ddl/healthcare_claims_domain.sql")


def setup_database():
    if DB_PATH.exists():
        DB_PATH.unlink()

    engine = create_engine(f"sqlite:///{DB_PATH}")
    statements = [stmt.strip() for stmt in DDL_PATH.read_text().split(";") if stmt.strip()]
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    return engine


def build_patients(count: int = 800) -> pd.DataFrame:
    risk_tiers = ["LOW", "MEDIUM", "HIGH", "COMPLEX"]
    rows = []
    for patient_id in range(1, count + 1):
        created_at = fake.date_between(start_date="-4y", end_date="-60d")
        rows.append({
            "HC_PATIENT_ID": patient_id,
            "PATIENT_MRN": f"MRN-{patient_id:07d}",
            "PATIENT_NAME": fake.name(),
            "PATIENT_DOB": fake.date_of_birth(minimum_age=1, maximum_age=92).isoformat(),
            "PATIENT_GENDER_CD": random.choice(["M", "F", "X"]),
            "PATIENT_CITY": fake.city(),
            "PATIENT_RISK_TIER": random.choices(risk_tiers, weights=[0.42, 0.33, 0.17, 0.08])[0],
            "PATIENT_CREATED_AT": created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return pd.DataFrame(rows)


def build_providers(count: int = 120) -> pd.DataFrame:
    specialties = ["CARD", "ORTHO", "ONCO", "NEURO", "PRIMARY", "ER", "RAD", "SURG"]
    rows = []
    for provider_id in range(1, count + 1):
        created_at = fake.date_between(start_date="-6y", end_date="-120d")
        rows.append({
            "HC_PROVIDER_ID": provider_id,
            "PROVIDER_NPI": fake.numerify(text="##########"),
            "PROVIDER_NAME": f"Dr. {fake.name()}",
            "SPECIALTY_CD": random.choice(specialties),
            "PROVIDER_CITY": fake.city(),
            "ACTIVE_FLG": random.choices(["Y", "N"], weights=[0.92, 0.08])[0],
            "PROVIDER_CREATED_AT": created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })
    return pd.DataFrame(rows)


def build_encounters(patients: pd.DataFrame, providers: pd.DataFrame, count: int = 3200) -> pd.DataFrame:
    encounter_types = ["INPATIENT", "OUTPATIENT", "ER", "OBSERVATION"]
    diagnoses = ["I10", "E11.9", "M54.5", "J18.9", "S72.0", "Z00.0", "K21.9", "R07.9"]
    discharge_status = [None, "HOME", "TRANSFER", "EXPIRED", "AMA"]
    patient_ids = patients["HC_PATIENT_ID"].tolist()
    provider_ids = providers["HC_PROVIDER_ID"].tolist()
    rows = []
    for encounter_id in range(1, count + 1):
        start = fake.date_time_between(start_date="-400d", end_date="-2d")
        encounter_type = random.choices(encounter_types, weights=[0.14, 0.52, 0.21, 0.13])[0]
        duration_hours = random.randint(1, 6) if encounter_type in {"OUTPATIENT", "ER"} else random.randint(8, 120)
        end = start + timedelta(hours=duration_hours)
        rows.append({
            "HC_ENCOUNTER_ID": encounter_id,
            "HC_PATIENT_ID": random.choice(patient_ids),
            "HC_PROVIDER_ID": random.choice(provider_ids),
            "ENCOUNTER_NO": f"ENC-{2026}{encounter_id:06d}",
            "ENCOUNTER_TYPE_CD": encounter_type,
            "ENCOUNTER_START_TS": start.strftime("%Y-%m-%d %H:%M:%S"),
            "ENCOUNTER_END_TS": end.strftime("%Y-%m-%d %H:%M:%S"),
            "PRIMARY_DIAG_CD": random.choice(diagnoses),
            "DISCHARGE_STATUS_CD": random.choice(discharge_status),
        })
    return pd.DataFrame(rows)


def build_claims(encounters: pd.DataFrame, count: int = 4200) -> tuple[pd.DataFrame, pd.DataFrame]:
    payer_codes = ["COMMERCIAL", "MEDICARE", "MEDICAID", "SELF_PAY"]
    claim_statuses = ["SUBMITTED", "PENDED", "PAID", "DENIED"]
    denial_reasons = [None, None, None, "MED_NEC", "AUTH_MISSING", "CODING_ERR", "ELIGIBILITY"]
    procedures = ["99213", "71045", "27447", "93000", "70450", "80053", "J1100", "97110"]
    rev_codes = ["0450", "0250", "0300", "0360", "0420", "0270"]

    encounter_ids = encounters["HC_ENCOUNTER_ID"].tolist()
    claim_rows = []
    line_rows = []
    line_id = 1

    for claim_id in range(1, count + 1):
        encounter_id = random.choice(encounter_ids)
        submit_dt = fake.date_between(start_date="-360d", end_date="-1d")
        status = random.choices(claim_statuses, weights=[0.18, 0.08, 0.61, 0.13])[0]
        paid_dt = None
        if status == "PAID":
            paid_dt = submit_dt + timedelta(days=random.randint(7, 45))
        line_count = random.randint(1, 5)
        total_amt = 0.0
        denial_reason = random.choice(denial_reasons) if status == "DENIED" else None
        for _ in range(line_count):
            units = random.randint(1, 6)
            billed = round(random.uniform(45, 1800), 2)
            allowed = round(billed * random.uniform(0.55, 0.95), 2)
            paid = round(allowed * random.uniform(0.7, 1.0), 2) if status == "PAID" else 0.0
            total_amt += billed
            line_rows.append({
                "HC_CLAIM_LINE_ID": line_id,
                "HC_CLAIM_ID": claim_id,
                "PROC_CD": random.choice(procedures),
                "UNITS_CNT": units,
                "BILLED_AMT": billed,
                "ALLOWED_AMT": allowed,
                "PAID_AMT": paid,
                "REV_CODE": random.choice(rev_codes),
            })
            line_id += 1

        claim_rows.append({
            "HC_CLAIM_ID": claim_id,
            "HC_ENCOUNTER_ID": encounter_id,
            "CLAIM_NO": f"CLM-{2026}{claim_id:06d}",
            "PAYER_CD": random.choice(payer_codes),
            "CLAIM_STATUS_CD": status,
            "CLAIM_SUBMIT_DT": submit_dt.isoformat(),
            "CLAIM_PAID_DT": paid_dt.isoformat() if paid_dt else None,
            "CLAIM_TOTAL_AMT": round(total_amt, 2),
            "DENIAL_REASON_CD": denial_reason,
        })

    return pd.DataFrame(claim_rows), pd.DataFrame(line_rows)


def main():
    logger.info("Creating healthcare claims database at %s", DB_PATH)
    engine = setup_database()
    patients = build_patients()
    providers = build_providers()
    encounters = build_encounters(patients, providers)
    claims, claim_lines = build_claims(encounters)

    patients.to_sql("HC_PATIENT", engine, if_exists="append", index=False)
    providers.to_sql("HC_PROVIDER", engine, if_exists="append", index=False)
    encounters.to_sql("HC_ENCOUNTER", engine, if_exists="append", index=False)
    claims.to_sql("HC_CLAIM", engine, if_exists="append", index=False)
    claim_lines.to_sql("HC_CLAIM_LINE", engine, if_exists="append", index=False)

    logger.info(
        "Healthcare claims DB created with %s patients, %s providers, %s encounters, %s claims, %s lines",
        len(patients), len(providers), len(encounters), len(claims), len(claim_lines),
    )


if __name__ == "__main__":
    main()
