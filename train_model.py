"""
Train and save the Supply Chain Delay Prediction ML model.
Uses synthetic historical data with realistic patterns.
"""
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)

def generate_training_data(n=2000):
    distances = np.random.uniform(10, 2000, n)
    weather = np.random.choice([0, 1], n, p=[0.65, 0.35])   # 0=Good, 1=Bad
    traffic = np.random.choice([0, 1], n, p=[0.55, 0.45])   # 0=Low, 1=High

    # Realistic delay formula
    base_delay = distances * 0.03                            # ~3 min per 100km
    weather_impact = weather * np.random.uniform(15, 45, n)  # Bad weather adds 15-45 min
    traffic_impact = traffic * np.random.uniform(20, 60, n)  # High traffic adds 20-60 min
    interaction = weather * traffic * np.random.uniform(10, 25, n)  # Combined effect
    noise = np.random.normal(0, 5, n)

    delay = base_delay + weather_impact + traffic_impact + interaction + noise
    delay = np.clip(delay, 0, 300)

    return pd.DataFrame({
        'distance': distances,
        'weather': weather,
        'traffic': traffic,
        'delay': delay
    })

def train_and_save():
    print("Generating training data...")
    df = generate_training_data(2000)

    X = df[['distance', 'weather', 'traffic']]
    y = df['delay']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training Gradient Boosting model...")
    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        min_samples_split=5,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Model Performance → MAE: {mae:.2f} min | R²: {r2:.4f}")

    os.makedirs('models', exist_ok=True)
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print("Model and scaler saved to models/")
    return mae, r2

if __name__ == '__main__':
    train_and_save()
