import joblib
import pandas as pd
import numpy as np

def predict_solar_power(temperature, humidity, pressure, weather_condition, hour):
    # Load model and scaler
    try:
        model = joblib.load('solar_model.pkl')
        scaler = joblib.load('scaler.pkl')
    except FileNotFoundError:
        print("Model files not found. Please run compile_metrics.py first.")
        return

    # Prepare input features
    # Features: ['temperature_c', 'humidity_pct', 'pressure_hpa', 'weather_condition', 'hour']
    input_data = np.array([[temperature, humidity, pressure, weather_condition, hour]])
    
    # Scale features
    input_scaled = scaler.transform(input_data)
    
    # Predict
    power = model.predict(input_scaled)[0]
    return max(0, power) # Ensure non-negative

if __name__ == "__main__":
    print("--- Solar Power Inference ---")
    # Example input: 25°C, 45% Humidity, 1013 hPa, Clear (0), 12 PM
    temp = 30.0
    hum = 45.0
    pres = 1012.0
    cond = 0 # Clear
    hr = 12 # Noon
    
    pred = predict_solar_power(temp, hum, pres, cond, hr)
    print(f"Inputs: Temp={temp}C, Humidity={hum}%, Pressure={pres}hPa, Cond={cond}, Hour={hr}")
    print(f"Predicted Solar Power: {pred:.2f} kW")
