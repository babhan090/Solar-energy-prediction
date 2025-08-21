import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from datetime import datetime

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%H:%M')
    df['Timestamp'] = df['Timestamp'].dt.hour * 60 + df['Timestamp'].dt.minute

    le = LabelEncoder()
    df['Condition'] = le.fit_transform(df['Condition'])

    scaler = StandardScaler()
    df[['Timestamp', 'Condition']] = scaler.fit_transform(df[['Timestamp', 'Condition']])

    return df, le, scaler

def train_and_predict(df, unknown_time, le, scaler, condition_input):
    X = df[['Timestamp', 'Condition']]
    y_R1 = df['Current_R1 (mA)']
    y_R2 = df['Current_R2 (mA)']
    y_R3 = df['Current_R3 (mA)']

    X_train, X_test, y_train_R1, y_test_R1 = train_test_split(X, y_R1, test_size=0.2, random_state=42)
    _, _, y_train_R2, y_test_R2 = train_test_split(X, y_R2, test_size=0.2, random_state=42)
    _, _, y_train_R3, y_test_R3 = train_test_split(X, y_R3, test_size=0.2, random_state=42)

    model_R1 = LinearRegression().fit(X_train, y_train_R1)
    model_R2 = LinearRegression().fit(X_train, y_train_R2)
    model_R3 = LinearRegression().fit(X_train, y_train_R3)

    unknown_data = pd.DataFrame({
        'Timestamp': [unknown_time],
        'Condition': [le.transform([condition_input])[0]]
    })

    unknown_data_scaled = scaler.transform(unknown_data)

    pred_R1 = model_R1.predict(unknown_data_scaled)
    pred_R2 = model_R2.predict(unknown_data_scaled)
    pred_R3 = model_R3.predict(unknown_data_scaled)

    return pred_R1[0], pred_R2[0], pred_R3[0]
