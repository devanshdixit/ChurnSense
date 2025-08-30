from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(7)

OUT = Path("data")
OUT.mkdir(parents=True, exist_ok=True)

N_CUSTOMERS = 1200
months = pd.date_range("2021-01-01", "2025-06-01", freq="MS")

rows = []
for cid in range(N_CUSTOMERS):
    start_offset = np.random.randint(0, 12)  # some customers start later
    tenure = np.random.randint(8, len(months) - start_offset)
    # 20% churners, churn near the end of observed window
    churn_prob = 0.20
    will_churn = np.random.rand() < churn_prob
    churn_m = None
    if will_churn:
        end_idx = start_offset + tenure - np.random.randint(1, 6)  # churn near end
        churn_m = months[min(end_idx, len(months)-1)]

    base_logins = np.random.randint(10, 40)
    base_txn = np.random.randint(20, 80)
    base_services = np.random.randint(1, 5)

    for i, m in enumerate(months[start_offset: start_offset + tenure]):
        churn_flag = 1 if (churn_m is not None and m >= churn_m) else 0

        # Behavior degrades as churn approaches
        decay = 1.0 if not churn_flag else max(0.1, 1.0 - 0.15 * (i))
        season = 1.0 + 0.1*np.sin(2*np.pi*(m.month/12.0))

        logins = max(0, int(np.random.normal(base_logins*season*decay, 3)))
        txns = max(0, int(np.random.normal(base_txn*season*decay, 8)))
        services = max(0, int(np.random.normal(base_services*decay, 1)))

        rows.append([cid, m, logins, txns, services, churn_flag, i+1])  # tenure_months=i+1

df = pd.DataFrame(rows, columns=["customer_id","month","logins","transactions","services","churn","tenure_months"])
df.to_csv(OUT / "synthetic_events.csv", index=False)
print(f"Wrote {len(df):,} rows to data/synthetic_events.csv")
