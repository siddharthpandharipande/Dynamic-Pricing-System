import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import joblib

# Load the dataset
data = pd.read_csv("dynamic_pricing_synthetic.csv")

# Feature engineering and preprocessing
# Encode categorical variables
label_encoders = {}
categorical_cols = ['category', 'user_segment', 'season']
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Define features and target
X = data.drop(columns=['optimal_price', 'product_id'])  # Exclude product_id as it's likely not a useful feature
y = data['optimal_price']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize XGBoost model with early_stopping_rounds in constructor
model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    early_stopping_rounds=20  # MOVED THIS HERE
)

# Fit the model (removed early_stopping_rounds from here)
model.fit(
    X_train, 
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=10
)

# Evaluate the model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"Mean Absolute Error: {mae:.2f}")

# Save the model and label encoders
joblib.dump(model, "dynamic_pricing_xgb_model.pkl")
joblib.dump(label_encoders, "dynamic_pricing_label_encoders.pkl")

print("Model and label encoders saved successfully!")