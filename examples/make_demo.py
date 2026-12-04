"""Writes a small, deliberately leaky dataset to try the tool on."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 6000
data = pd.DataFrame({
    "loan_id": np.arange(n),
    "customer_id": rng.integers(0, 1500, n),
    "income": rng.lognormal(11, 0.5, n).round(0),
    "tenure_months": rng.integers(6, 120, n),
    "city": rng.choice(["Pune", "Delhi", "Kochi", "Jaipur"], n),
})
risk = 0.00001 * (150_000 - data["income"]) + rng.normal(0, 1, n)
data["defaulted"] = (risk > 1).astype(int)
data["recovery_calls"] = data["defaulted"] * rng.integers(1, 9, n)
data["application_year"] = 2021 + (np.arange(n) >= 4500) * 2 + rng.integers(0, 2, n)

out = Path(__file__).parent
train, test = data.iloc[:4500], data.iloc[4500:]
test = pd.concat([test, train.sample(120, random_state=1)])
train.to_csv(out / "train.csv", index=False)
test.drop(columns="defaulted").to_csv(out / "test.csv", index=False)
print(f"wrote {out / 'train.csv'} and {out / 'test.csv'}")
