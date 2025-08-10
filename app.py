from flask import Flask, jsonify, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = joblib.load('house_price_prediction.pkl')

# Define the feature columns (must match training)
feature_columns = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "waterfront", "view", "condition",
    "yr_built", "yr_renovated"
]

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data
        data = request.get_json()

        # Print received values (for debugging)
        print(data["bedrooms"])
        print(data["bathrooms"])
        print(data["sqft_living"])
        print(data["sqft_lot"])
        print(data["floors"])
        print(data["waterfront"])
        print(data["view"])
        print(data["condition"])
        print(data["yr_built"])
        print(data["yr_renovated"])

        # Create DataFrame with column names (critical!)
        input_data = pd.DataFrame([{
            "bedrooms": float(data["bedrooms"]),
            "bathrooms": float(data["bathrooms"]),
            "sqft_living": float(data["sqft_living"]),
            "sqft_lot": float(data["sqft_lot"]),
            "floors": float(data["floors"]),
            "waterfront": int(data["waterfront"]),
            "view": int(data["view"]),
            "condition": int(data["condition"]),
            "yr_built": int(data["yr_built"]),
            "yr_renovated": int(data["yr_renovated"])
        }])

        # Now predict — XGBoost can see the feature names
        prediction = model.predict(input_data)[0]

        # Return result as JSON
        return jsonify({
            "predicted_price": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='localhost', port=5000)