import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions  # type: ignore

app = Flask(__name__)

# Load MobileNetV2 pre-trained on ImageNet
print("Loading MobileNetV2 model...")
model = MobileNetV2(weights='imagenet')
print("Model loaded successfully.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Extract base64 string
        image_data = data['image']
        if "," in image_data:
            image_data = image_data.split(",")[1]
            
        image_bytes = base64.b64decode(image_data)
        
        # Decode image using OpenCV
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Failed to decode image'}), 400
            
        # OpenCV loads as BGR, convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to 224x224 (required input size for MobileNetV2)
        img = cv2.resize(img, (224, 224))
        
        # Preprocess for MobileNetV2
        img_array = np.expand_dims(img, axis=0)
        img_array = preprocess_input(img_array.astype(np.float32))
        
        # Run inference
        predictions = model.predict(img_array)
        top3_preds = decode_predictions(predictions, top=3)[0]
        
        # Format results with a 20% confidence threshold
        CONFIDENCE_THRESHOLD = 0.20
        results = [
            {'class': pred[1], 'confidence': float(pred[2])} 
            for pred in top3_preds if float(pred[2]) > CONFIDENCE_THRESHOLD
        ]
        
        # If no prediction meets the threshold, return a placeholder
        if not results:
            results = [{'class': 'No clear object detected', 'confidence': 0.0}]
        
        return jsonify({'predictions': results})
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run on 0.0.0.0:5000 to be accessible in cloud environments
    app.run(host='0.0.0.0', port=5000, ssl_context='adhoc')
