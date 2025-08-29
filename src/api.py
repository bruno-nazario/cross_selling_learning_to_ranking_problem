import pandas as pd
from flask import Flask, request, Response, jsonify
from health_insurance import HealthInsurance
import traceback

# Initialize model and API
predictor = HealthInsurance(model_path='../models/')

app = Flask(__name__)

@app.route('/health', methods=['GET'])
def health_check():
    """Check if the API is running"""
    return jsonify({
        'status': 'healthy' if predictor else 'unhealthy',
        'model_loaded': predictor is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
        
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert to DataFrame
        if isinstance(data, dict):
            df = pd.DataFrame([data])  # Single record
        else:
            df = pd.DataFrame(data)    # Multiple records
        
        # Make prediction
        result = predictor.predict(df)
        
        return Response(result, status=200, mimetype='application/json')
        
    except Exception as e:
        print(f"Prediction error: {e}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    if predictor:
        print("Starting API")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("Cannot start API without a loaded model")
