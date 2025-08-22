
# Covid-19 Prediction Web App (Cases per Million)

This Flask app predicts **Covid-19 cases per million population** using a trained RandomForest model.

## Setup
```bash
cd covid_webapp_cases_per_million
pip install flask pandas scikit-learn joblib
cp ../compact.csv .
python train_model.py
python app.py
```

Open http://127.0.0.1:5000
