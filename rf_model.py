import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

def run_rf_pipeline(file_path, sample_input):
    data = pd.read_csv(file_path)

    features = ["V1", "I1", "V2", "I2", "V3", "I3"]
    labels = ["P1", "P2", "P3"]

    X = data[features]
    y = data[labels]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)

    predicted_output = model.predict(sample_input)

    return mse, predicted_output
