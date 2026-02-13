from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

import os

# Load model and scaler
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'solar_model.pkl')
    scaler_path = os.path.join(base_dir, 'scaler.pkl')
    
    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("Model and Scaler loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading model: {e}")
    print("Please run compile_metrics.py first.")
    model = None
    scaler = None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    params = {}
    
    if request.method == 'POST':
        try:
            # Get data from form
            temp = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            pressure = float(request.form['pressure'])
            condition = int(request.form['condition'])
            hour = int(request.form['hour'])
            
            # Store params to repopulate form
            params = {
                'temperature': temp,
                'humidity': humidity,
                'pressure': pressure,
                'condition': condition,
                'hour': hour
            }
            
            if model and scaler:
                # Prepare input features: ['temperature_c', 'humidity_pct', 'pressure_hpa', 'weather_condition', 'hour']
                input_data = np.array([[temp, humidity, pressure, condition, hour]])
                
                # Scale features
                input_scaled = scaler.transform(input_data)
                
                # Predict
                pred_val = model.predict(input_scaled)[0]
                prediction = max(0, pred_val) # Ensure non-negative
                
        except Exception as e:
            print(f"Prediction Error: {e}")
            prediction = "Error"

    return render_template('index.html', prediction=prediction, params=params)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
