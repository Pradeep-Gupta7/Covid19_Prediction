from flask import Flask, request, render_template
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
with open("covid_model.pkl", "rb") as f:
    model = pickle.load(f)

# Features used in training
feature_cols = [
    "population", "population_density", "median_age", "life_expectancy",
    "gdp_per_capita", "extreme_poverty", "diabetes_prevalence",
    "handwashing_facilities", "hospital_beds_per_thousand", "human_development_index"
]

# Load your dataset once for the list of countries
df = pd.read_csv("compact.csv")     # <--- your dataset file
countries = sorted(df["country"].unique().tolist())   # <--- the column that has the country names

@app.route("/")
def home():
    return render_template(
        "index.html",
        countries=countries,
        feature_cols=feature_cols,
        prediction_text=None
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values from form
        input_data = [float(request.form[col]) for col in feature_cols]

        # Make prediction
        prediction = model.predict([input_data])[0]

        return render_template(
            "index.html",
            countries=countries,
            feature_cols=feature_cols,
            prediction_text=f"Predicted COVID-19 cases per million: {prediction:.2f}"
        )
    except Exception as e:
        return render_template(
            "index.html",
            countries=countries,
            feature_cols=feature_cols,
            prediction_text=f"❌ Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)
