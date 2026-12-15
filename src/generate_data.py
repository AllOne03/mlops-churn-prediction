import pandas as pd
import numpy as np

# set seed agar hasil data selalu konsisten (reproducible)
np.random.seed(42)

n_samples = 500
data = pd.DataFrame({
    "tenure_months": np.random.randint(1, 60, n_samples),
    "monthly_charges": np.random.uniform(20.0, 120.0, n_samples).round(2),
    "support_calls": np.random.randint(0, 6, n_samples),
})

churn_prob = (data["support_calls"] * 0.12) + (data["monthly_charges"] / 300) - (data["tenure_months"] / 150)
data["churn"] = (churn_prob > 0.46).astype(int)

data.to_csv("data/customer.csv", index=False)
print("Dataset berhasil dibuat di data/customers.csv!")