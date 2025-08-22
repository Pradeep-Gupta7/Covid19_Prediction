import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("compact.csv")

# ✅ Ensure correct columns exist
if "country" not in df.columns or "total_cases_per_million" not in df.columns:
    raise ValueError("CSV must contain 'country' and 'total_cases_per_million' columns!")

# Select features for training
feature_cols = [
    "population", "population_density", "median_age", "life_expectancy",
    "gdp_per_capita", "extreme_poverty", "diabetes_prevalence",
    "handwashing_facilities", "hospital_beds_per_thousand", "human_development_index"
]

# ✅ Handle missing values
if df.dropna(subset=feature_cols + ["total_cases_per_million"]).empty:
    print("⚠️ Warning: No rows left after dropping NaNs. Filling missing values with 0 instead.")
    df = df.fillna(0)
else:
    df = df.dropna(subset=feature_cols + ["total_cases_per_million"])

X = df[feature_cols]
y = df["total_cases_per_million"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
with open("covid_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as covid_model.pkl")
