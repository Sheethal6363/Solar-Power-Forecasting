import pandas as pd
import numpy as np
import math
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('weather_training_data.csv')

# --- Synthetic Target Generation ---
# Convert timestamp to datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour

def generate_solar_power(row):
    hour = row['hour']
    condition = row['weather_condition'] # Assuming 0=Clear, 1=Cloudy, 2=Rainy (Hypothetical)
    
    # Base power: Parabolic curve (Sunrise ~6AM, Sunset ~6PM)
    if 6 <= hour <= 18:
        # Peak at noon (hour 12)
        base_power = 1000 * math.sin((hour - 6) * math.pi / 12)
    else:
        base_power = 0
        
    # Weather impact
    weather_factor = 1.0
    if condition == 1: # Cloudy
        weather_factor = 0.6
    elif condition == 2: # Rainy
        weather_factor = 0.2
        
    # Random noise
    noise = np.random.normal(0, 50) 
    
    final_power = (base_power * weather_factor) + noise
    return max(0, final_power) # Power represents kW or W

df['solar_power'] = df.apply(generate_solar_power, axis=1)

# Features (X) include Weather + Time features (Hour is critical)
# Using 'hour' as a feature helps the model learn the daily cycle
X = df[['temperature_c', 'humidity_pct', 'pressure_hpa', 'weather_condition', 'hour']].values
y = df['solar_power'].values

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split for training
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
