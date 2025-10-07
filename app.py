from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from torchvision import transforms, models
from PIL import Image
import io
import os

UPLOAD_FOLDER = "uploads"  # folder to save uploaded images
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # create folder if it doesn't exist

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Allow all origins (for development). For production, restrict origins.

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained model
model = models.resnet18(weights=None)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 2)  # 2 classes
model.load_state_dict(torch.load("model/resnet18_finetuned.pth", map_location=device))
model = model.to(device)
model.eval()

# Class names
classes = ['healthy', 'cancer']

# Image processing function
def process_image(image_bytes):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = transform(image).unsqueeze(0)
    return image.to(device)

# Prediction function
def predict(image_bytes):
    image = process_image(image_bytes)
    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)
    return classes[pred.item()]

@app.route('/', methods=['GET'])
def home():
    return "Welcome to the Image Classification API. Use the /predict endpoint to classify images."

# Route for prediction

@app.route('/predict', methods=['POST'])
def predict_route():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # Save file locally
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        # Read bytes for prediction
        with open(file_path, 'rb') as f:
            image_bytes = f.read()
        prediction = predict(image_bytes)

        return jsonify({
            'prediction': prediction,
            'saved_path': file_path  # optional, return saved location
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Run the app
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)