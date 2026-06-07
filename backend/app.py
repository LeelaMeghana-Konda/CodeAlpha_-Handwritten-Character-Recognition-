from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
import os
import numpy as np
from utils import preprocess_image

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# Load labels for EMNIST
EMNIST_LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

# Models cache
models = {}



def get_model(model_name):
    if model_name not in models:
        # Use absolute path relative to this file
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'models', f'{model_name}_model.keras')
        
        if os.path.exists(model_path):
            try:
                models[model_name] = tf.keras.models.load_model(model_path)
                print(f"Successfully loaded model: {model_name}")
            except Exception as e:
                print(f"Error loading model {model_name}: {e}")
                return None
        else:
            print(f"Model file not found: {model_path}")
            return None
    return models[model_name]

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image provided'}), 400
    
    model_type = data.get('type', 'mnist') # Default to mnist
    image_base64 = data['image']
    
    model = get_model(model_type)
    if not model:
        return jsonify({'error': f'Model {model_type} not found. Please train it first.'}), 404
    
    try:
        processed_img = preprocess_image(image_base64)
        prediction = model.predict(processed_img)
        
        # Get top result
        class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][class_idx])
        
        if model_type == 'emnist':
            label = EMNIST_LABELS[class_idx]
        else:
            label = str(class_idx)
            
        return jsonify({
            'label': label,
            'confidence': confidence,
            'all_predictions': { 
                (EMNIST_LABELS[i] if model_type == 'emnist' else str(i)): float(prediction[0][i]) 
                for i in range(len(prediction[0])) 
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status', methods=['GET'])
def status():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'models')
    if not os.path.exists(model_dir):
        return jsonify({
            'status': 'online',
            'available_models': [],
            'message': 'Models directory not found. Please train models first.'
        })
    available_models = [f.replace('_model.keras', '') for f in os.listdir(model_dir) if f.endswith('.keras')]
    return jsonify({
        'status': 'online',
        'available_models': available_models
    })

@app.route('/')
def home():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(app.static_folder, path)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
