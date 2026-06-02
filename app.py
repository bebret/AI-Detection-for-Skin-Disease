from ultralytics import YOLO
from flask import Flask, request, jsonify, render_template_string
from PIL import Image
import io
import os

# The server will look for your model file in the same folder
MODEL_PATH = "best.pt" # ⚠️ Change this to your actual model file name (e.g., 'model.pt')
model = YOLO(MODEL_PATH)

app = Flask(__name__)

# --- Paste your EXACT HTML_TEMPLATE here ---
HTML_TEMPLATE = ''' 
<!DOCTYPE html>
<html lang="id">
</html>
'''

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image'}), 400
    file = request.files['image']
    image = Image.open(io.BytesIO(file.read())).convert('RGB')
    results = model(image, imgsz=416, verbose=False)
    probs = results.probs
    if probs is not None:
        prob_values = probs.data.cpu().numpy()
        names = results.names
        predictions = {names.get(idx, f'Class_{idx}'): float(prob) for idx, prob in enumerate(prob_values)}
        return jsonify({'predictions': predictions})
    return jsonify({'error': 'Prediction failed'}), 500

if __name__ == '__main__':
    # Cloud servers assign a random port, so we must tell Flask to listen to it
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)