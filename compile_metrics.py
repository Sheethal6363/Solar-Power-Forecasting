from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from Preparing import X_train, X_test, y_train, y_test, scaler
import numpy as np

# Define the model (Regressor)
# Logic: 64 neurons -> 32 neurons -> Output (Continuous value)
model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)

# Train the model
print("Training Solar Power Prediction Model...")
model.fit(X_train, y_train)

# Evaluate
print("Evaluating model...")
predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print(f"Model RMSE: {rmse:.2f} kW")
print(f"Model R2 Score: {r2:.4f}")

import joblib

# Save model and scaler
joblib.dump(model, 'solar_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and Scaler saved to disk.")

# Example Inference
print(f"Sample Prediction: {predictions[0]:.2f} kW (Actual: {y_test[0]:.2f} kW)")
