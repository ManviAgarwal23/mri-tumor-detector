import os
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import io
from PIL import Image

app = Flask(__name__, static_folder='../frontend')

# Load model once at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'mri_brain_tumor_model.h5')
model = load_model(MODEL_PATH)

# Update these labels to match YOUR model's output classes
CLASS_LABELS = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # Read and preprocess image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img = img.resize((224, 224))   # change to your model's expected input size
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # normalize

        # Predict
        predictions = model.predict(img_array)
        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))
        predicted_label = CLASS_LABELS[predicted_index]

        return jsonify({
            'prediction': predicted_label,
            'confidence': round(confidence * 100, 2),
            'all_probabilities': {
                CLASS_LABELS[i]: round(float(predictions[0][i]) * 100, 2)
                for i in range(len(CLASS_LABELS))
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'Model loaded and running'})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)