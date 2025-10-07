import torch
from torchvision import transforms, models
from PIL import Image

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load model architecture
model = models.resnet18(weights=None)
num_features = model.fc.in_features
model.fc = torch.nn.Linear(num_features, 2)  # 2 classes

# Load trained weights
model.load_state_dict(torch.load("resnet18_finetuned.pth", map_location=device))
model = model.to(device)
model.eval()  # set to evaluation mode

# Class names (same as in training)
classes = ['healthy', 'cancer']  # replace with your actual class names, e.g., ['healthy', 'cancer']


def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # add batch dimension
    return image.to(device)


def predict(image_path):
    image = process_image(image_path)
    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)
    return classes[pred.item()]


image_path = "dataset_split/test/cancer/12.jpg" # path to your image
prediction = predict(image_path)
print(f"Predicted Class: {prediction}")