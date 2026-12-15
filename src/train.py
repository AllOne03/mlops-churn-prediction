import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

#muat dataset
df = pd.read_csv("data/customers.csv")
X = df[["tenure_months", "monthly_charges", "support_calls"]]
y = df["churn"]

# bagi data menjadi data latih (80%) dan data uji (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#latih model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

#evaluasi Akurasi pada data uji
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Akurasi Model: {accuracy:.2f}")

#simpan model ke folder models
joblib.dump(model, "models/churn_model.pkl")
print("Model berhasil disimpan di models/churn_model.pkl!")