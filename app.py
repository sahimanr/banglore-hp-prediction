import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load Dataset & Extract Locations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'cleaned_bhp.csv')

df = pd.read_csv(CSV_PATH)
LOCATIONS = sorted(df['location'].dropna().unique().tolist())

# Load Model Pipeline
MODEL_PATH = os.path.join(BASE_DIR, 'ridgemdl.pkl')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, 'ridge_mdl.pkl')

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html', locations=LOCATIONS)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Support both JSON payload and Form submit data
        data = request.get_json(silent=True) or request.form
        
        location = data.get('location')
        total_sqft = float(data.get('total_sqft', 0))
        bhk = int(data.get('bhk', 0))
        bath = float(data.get('bath', 0))

        if not location or location not in LOCATIONS:
            return jsonify({'success': False, 'error': 'Please select a valid location'}), 400
        
        if total_sqft <= 0:
            return jsonify({'success': False, 'error': 'Total square feet must be greater than 0'}), 400
            
        if bhk <= 0 or bath <= 0:
            return jsonify({'success': False, 'error': 'BHK and Bathrooms must be at least 1'}), 400

        # Model feature order: ['location', 'total_sqft', 'bath', 'bhk']
        input_df = pd.DataFrame([[location, total_sqft, bath, bhk]], 
                                columns=['location', 'total_sqft', 'bath', 'bhk'])
        
        predicted_lakhs = float(model.predict(input_df)[0])
        
        # Format predicted price in Lakhs / Crores
        if predicted_lakhs < 0:
            formatted_price = "₹ 0.00 (Estimate out of bounds)"
            price_per_sqft = 0
        elif predicted_lakhs >= 100:
            crores = predicted_lakhs / 100.0
            formatted_price = f"₹ {crores:.2f} Cr"
            price_per_sqft = round((predicted_lakhs * 100000) / total_sqft)
        else:
            formatted_price = f"₹ {predicted_lakhs:.2f} Lakh"
            price_per_sqft = round((predicted_lakhs * 100000) / total_sqft)

        return jsonify({
            'success': True,
            'prediction_lakhs': round(predicted_lakhs, 2),
            'formatted_price': formatted_price,
            'price_per_sqft': f"₹ {price_per_sqft:,.0f} / sq.ft",
            'input': {
                'location': location,
                'total_sqft': total_sqft,
                'bhk': bhk,
                'bath': bath
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
        host='0.0.0.0',
        port=int(os.environ.get('PORT', 5000)),
        debug=False
