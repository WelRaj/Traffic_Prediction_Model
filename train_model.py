# Updated train_model.py (Final Version - Ignores Area)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pickle

print(" Loading dataset...")
try:
    df = pd.read_csv("Banglore_traffic_Dataset.csv")
    print("\n Dataset loaded successfully!")
except FileNotFoundError:
    print(" ERROR: 'Banglore_traffic_Dataset.csv' not found!")
    exit()

# Cleaning
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].mean(), inplace=True)
df.drop_duplicates(inplace=True)
print("\n Missing values handled.")

# Feature Engineering
df["Date"] = pd.to_datetime(df["Date"], errors='coerce')
df.dropna(subset=['Date'], inplace=True)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["Weekday"] = df["Date"].dt.day_name()
print("\n Feature engineering done!")

# --- YAHAN HAI ASLI BADLAAV ---
print("\n Preparing features (Ignoring Area/Road to get varied results)...")
y = df["Congestion Level"]

# Hum Area/Road ko ignore kar rahe hain
cat_cols = ["Weather Conditions", "Roadwork and Construction Activity", "Weekday"]
num_cols = ["Year", "Month", "Day"]
X = df[cat_cols + num_cols] # X mein ab Area/Road nahi hai
print(f"Model ko {X.shape[1]} features par train kiya jayega.")
# --- BADLAAV KHATAM ---

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
], remainder='drop') # Baaki sabhi columns (Traffic Volume, Area Name etc.) ko ignore karo

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

results = []
print("\n Starting model training...")
for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])
    pipe.fit(X_train, y_train)
    y_test_pred = pipe.predict(X_test)
    results.append({
        "Model": name, "Test R2": r2_score(y_test, y_test_pred)
    })
    print(f" {name} | Test R²={r2_score(y_test, y_test_pred):.3f}")

# Pick best model
results_df = pd.DataFrame(results).sort_values(by="Test R2", ascending=False)
print("\n Model Results:\n", results_df)
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
print(f"\n Best Model: {best_model_name}")

# Save best model
final_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", best_model)])
final_pipeline.fit(X, y)
pickle.dump(final_pipeline, open("best_balanced_model.pkl", "wb"))
print("\n Model saved successfully as 'best_balanced_model.pkl' (Final Demo Version)")