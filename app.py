# Updated app.py (Final Demo Version)
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
from datetime import datetime 

# App setup
app = Flask(__name__)
CORS(app) 

# Model load karo
try:
    model = joblib.load('best_balanced_model.pkl')
    print("Model loaded successfully! (Demo Version)")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Area Coordinates (Sirf map par line dikhane ke liye)
AREA_COORDINATES = {
    "Indiranagar": [12.9719, 77.6412],
    "Whitefield": [12.9698, 77.7499],
    "Hebbal": [13.0355, 77.5970],
    "Electronic City": [12.8452, 77.6602],
    "Koramangala": [12.9352, 77.6245],
    "M.G. Road": [12.974, 77.607],
    "Jayanagar": [12.9308, 77.5838],
    "Yeshwanthpur": [13.0233, 77.5528],
    "Default": [12.9716, 77.5946]
}


@app.route('/predict_route', methods=['POST'])
def predict_route():
    if not model:
        return jsonify({'error': 'Model is not loaded!'}), 500

    try:
        data = request.get_json()
        print(f"Received data: {data}")
        
        # Inputs lo (Area/Road ab sirf coordinates ke liye use honge)
        start_area = data.get('start_area')
        dest_area = data.get('dest_area')
        weather = data.get('weather')
        roadwork = data.get('roadwork')

        # Date features lo
        now = datetime.now()
        year = data.get('year', now.year)
        month = data.get('month', now.month)
        day = data.get('day', now.day)
        weekday = data.get('weekday', now.strftime('%A'))

        # Model ke liye feature dictionary banao
        # (Ismein Area/Road nahi hai)
        feature_dict = {
            "Weather Conditions": weather,
            "Roadwork and Construction Activity": roadwork,
            "Weekday": weekday,
            "Year": year,
            "Month": month,
            "Day": day,
        }

        input_df = pd.DataFrame(feature_dict, index=[0])
        
        # Model ko SIRF EK BAAR call karo
        congestion = float(model.predict(input_df)[0])

        # Map ke liye coordinates lo
        start_coords = AREA_COORDINATES.get(start_area, AREA_COORDINATES["Default"])
        dest_coords = AREA_COORDINATES.get(dest_area, AREA_COORDINATES["Default"])

        # Frontend ko data bhejo
        return jsonify({
            'average_congestion': congestion, # Ab yeh average nahi, direct prediction hai
            'start_coords': start_coords,
            'dest_coords': dest_coords
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/')
def home():
    return "Bangalore Traffic API is running! (Final Demo Model)"

if __name__ == '__main__':
    app.run(debug=True, port=5000)