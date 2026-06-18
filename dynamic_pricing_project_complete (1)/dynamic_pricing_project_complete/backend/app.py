from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

# Load model and encoders at startup
model = None
label_encoders = None

try:
    model = joblib.load('models/dynamic_pricing_xgb_model.pkl')
    label_encoders = joblib.load('models/dynamic_pricing_label_encoders.pkl')
except Exception as e:
    print(f"Error loading model or encoders: {str(e)}")
    exit(1)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or label_encoders is None:
        return jsonify({"error": "Model not loaded"}), 500

    content = request.json
    data = content.get('data', [])

    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        df = pd.DataFrame(data)

        # Validate categorical features
        errors = []
        categorical_cols = ['category', 'user_segment', 'season']
        for col in categorical_cols:
            if col in df.columns:
                valid_categories = set(label_encoders[col].classes_)
                input_categories = set(df[col].unique())
                unseen = input_categories - valid_categories
                if unseen:
                    errors.append(f"Column '{col}' contains invalid categories: {', '.join(unseen)}")
        if errors:
            return jsonify({"error": "Validation failed", "details": errors}), 400

        # Label encode categorical features
        for col in categorical_cols:
            if col in df.columns:
                df[col] = label_encoders[col].transform(df[col])

        # Ensure numeric columns
        numeric_columns = [
            "unit_price", "competitor_price", "sales_velocity",
            "weekday", "weekend", "holiday", "previous_price"
        ]
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Add missing columns with default 0
        required_columns = model.get_booster().feature_names
        for col in required_columns:
            if col not in df.columns:
                df[col] = 0

        # Predict
        X = df[required_columns]
        predictions = model.predict(X)

        return jsonify({
            "predictions": predictions.tolist(),
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route('/categories', methods=['GET'])
def get_categories():
    return jsonify({
        'category': list(label_encoders['category'].classes_),
        'user_segment': list(label_encoders['user_segment'].classes_),
        'season': list(label_encoders['season'].classes_)
    })

@app.route('/feature_importance', methods=['GET'])
def feature_importance():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    importance = model.get_booster().get_score(importance_type='weight')
    return jsonify(importance)

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
