# ☀️ Solar Energy Prediction using Machine Learning

This project predicts **solar panel currents and power outputs** using machine learning models (Linear Regression & Random Forest).  
It uses sensor/environmental data such as time, condition, voltage, and current.

---

## 📂 Project Structure
- `src/linear_model.py` → Linear Regression model for predicting currents (R1, R2, R3)
- `src/rf_model.py` → Random Forest model for predicting power outputs (P1, P2, P3)
- `src/utils.py` → Utility functions (timestamp handling, input validation)
- `data/` → Sample dataset (CSV)
- `requirements.txt` → Python dependencies

---

## 🚀 How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/your-username/solar-energy-prediction.git
   cd solar-energy-prediction
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run Linear Regression pipeline:
   ```python
   from src.linear_model import load_and_preprocess_data, train_and_predict
   from src.utils import convert_to_minutes

   df, le, scaler = load_and_preprocess_data("data/solar.csv")
   unknown_time = convert_to_minutes("11:30")
   preds = train_and_predict(df, unknown_time, le, scaler, condition_input="Bright")
   print("Predicted Currents:", preds)
   ```

4. Run Random Forest pipeline:
   ```python
   from src.rf_model import run_rf_pipeline
   import numpy as np

   mse, preds = run_rf_pipeline("data/solar.csv", np.array([[820, 0.5, 828, 1.2, 816, 0.4]]))
   print("MSE:", mse)
   print("Predicted Power:", preds)
   ```

---

## 📊 Models Used
- Linear Regression
- Random Forest Regressor

---

## 📝 License
MIT License
