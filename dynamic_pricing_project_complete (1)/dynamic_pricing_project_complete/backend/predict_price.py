import pandas as pd
import joblib

# Load the model and encoders
model = joblib.load("dynamic_pricing_xgb_model.pkl")
label_encoders = joblib.load("dynamic_pricing_label_encoders.pkl")

# Prepare new data (example)
new_data = {
    'category': 'electronics',
    'user_segment': 'premium',
    'unit_price': 299.99,
    'competitor_price': 275.50,
    'sales_velocity': 45,
    'season': 'summer',
    'weekday': 3,
    'weekend': 0,
    'holiday': 0,
    'previous_price': 319.99
}

# Preprocess the new data
new_df = pd.DataFrame([new_data])
for col in label_encoders:
    if col in new_df.columns:  # Only encode if column exists
        new_df[col] = label_encoders[col].transform(new_df[col])

# Ensure all required columns are present
required_columns = model.get_booster().feature_names
for col in required_columns:
    if col not in new_df.columns:
        new_df[col] = 0  # Add missing columns with default value

# Make prediction
optimal_price = model.predict(new_df)
print(f"Recommended optimal price: {optimal_price[0]:.2f}")