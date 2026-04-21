# Extra Database Generator Scripts

These scripts are added only in the separate Relational Bayesian clone so you can manually generate more source databases and inspect how the pipeline behaves on other relational domains.

## Available generators

- `datasets/generate_healthcare_claims_data.py`
  - output: `datasets/healthcare_claims.db`
  - tables:
    - `HC_PATIENT`
    - `HC_PROVIDER`
    - `HC_ENCOUNTER`
    - `HC_CLAIM`
    - `HC_CLAIM_LINE`

- `datasets/generate_banking_ops_data.py`
  - output: `datasets/banking_ops.db`
  - tables:
    - `BK_CUSTOMER`
    - `BK_ACCOUNT`
    - `BK_CARD`
    - `BK_TRANSACTION`
    - `BK_FRAUD_CASE`

- `datasets/generate_manufacturing_ops_data.py`
  - output: `datasets/manufacturing_ops.db`
  - tables:
    - `MF_PLANT`
    - `MF_SUPPLIER`
    - `MF_PART`
    - `MF_WORK_ORDER`
    - `MF_WORK_ORDER_EVENT`

## How to run

From the clone root:

```powershell
python datasets/generate_healthcare_claims_data.py
python datasets/generate_banking_ops_data.py
python datasets/generate_manufacturing_ops_data.py
```

## Why these were added

These three additional sources give you different relational patterns:

- healthcare claims:
  patient -> encounter -> claim -> claim line

- banking operations:
  customer -> account -> card -> transaction -> fraud case

- manufacturing operations:
  plant -> work order -> work order event and supplier -> part

So you can manually test:

- parent-child FK integrity
- transactional/event-table behavior
- edge-case handling on different domains
- how the Relational Bayesian controller behaves outside telecom

## Important note

These scripts are just generated and kept here for manual use.

They are not wired into the app config automatically, so your existing running app stays unchanged until you decide to add any of them as data sources.
