from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    CLASSES = model.classes_
    print(f"Model loaded: {type(model).__name__}")
    print(f"Supported crops: {len(CLASSES)} classes")
except FileNotFoundError as e:
    raise RuntimeError(f"Model files not found. Run train_model.py first.\n{e}")

@app.route('/', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model': type(model).__name__,
        'classes': len(CLASSES),
        'message': 'Crop Recommendation API is running'
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON body'}), 400

        required = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({'error': f'Missing fields: {missing}'}), 400

        features = np.array([[
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        ]])
        scaled = scaler.transform(features)
        proba = model.predict_proba(scaled)[0]
        top_indices = np.argsort(proba)[::-1][:5]
        predictions = [
            {'crop': CLASSES[i], 'confidence': round(float(proba[i]) * 100, 2)}
            for i in top_indices
        ]
        return jsonify({'predictions': predictions})

    except ValueError as e:
        return jsonify({'error': f'Invalid value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)