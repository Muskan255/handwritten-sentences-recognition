import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import string
import numpy as np
import os

# Load the trained model with proper security settings
class EnhancedOCRModel(nn.Module):
    def __init__(self, num_chars):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Dropout2d(0.3)
        )
        self.rnn = nn.GRU(512 * 4, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(512, num_chars)
    
    def forward(self, x):
        x = self.cnn(x)
        batch, channels, height, width = x.size()
        x = x.permute(0, 3, 2, 1)
        x = x.reshape(batch, width, height * channels)
        x, _ = self.rnn(x)
        return self.fc(x)

# Load model - FIXED: using weights_only=False for trusted checkpoints
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
    # First try with weights_only=False (since it's your own trained model)
    checkpoint = torch.load(r'C:\Users\HP\Downloads\handwritten\handwritten\best_model.pth', 
                           map_location=device, 
                           weights_only=False)
    print("✓ Model loaded with weights_only=False")
except:
    # Alternative safe loading
    import torch.serialization
    torch.serialization.add_safe_globals([np.core.multiarray.scalar])
    checkpoint = torch.load(r'C:\Users\HP\Downloads\handwritten\handwritten\best_model.pth', 
                           map_location=device)
    print("✓ Model loaded with safe globals")

# Recreate character mapping
all_chars = string.ascii_letters + string.digits + string.punctuation + " "
char2idx = checkpoint.get('char2idx', {c: i+1 for i, c in enumerate(all_chars)})
idx2char = checkpoint.get('idx2char', {i: c for c, i in char2idx.items()})
num_chars = len(char2idx) + 1

model = EnhancedOCRModel(num_chars).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(model)

print("Model loaded successfully!")
print(f"Best validation loss: {checkpoint.get('val_loss', 'N/A')}")
print(f"Best validation accuracy: {checkpoint.get('val_accuracy', 'N/A')}")

# Prediction function
def predict_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((64, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    image = Image.open(image_path).convert('L')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        outputs = outputs.log_softmax(2)
    
    # CTC decoding
    _, max_indices = torch.max(outputs, dim=2)
    max_indices = max_indices.cpu().numpy()[0]
    
    predicted_text = []
    prev_char = -1
    for char_idx in max_indices:
        if char_idx != prev_char and char_idx != 0:
            predicted_text.append(idx2char.get(char_idx, ''))
        prev_char = char_idx
    
    return ''.join(predicted_text)

# Test on some images
print("\n=== TESTING MODEL ===")
test_images = [
    "test/0.jpg",
    "test/1.jpg", 
    "test/2.jpg",
]

for img_path in test_images:
    if os.path.exists(img_path):
        predicted = predict_image(img_path)
        print(f"Image: {os.path.basename(img_path)}")
        print(f"Predicted: {predicted}")
        
        # Show actual text from CSV for comparison
        try:
            df = pd.read_csv("labels.csv")
            actual_text = df[df['filename'] == os.path.basename(img_path)]['text'].values
            if len(actual_text) > 0:
                print(f"Actual:    {actual_text[0]}")
        except:
            pass
        print("-" * 50)

# Interactive testing
print("\n=== INTERACTIVE TESTING ===")
print("Enter image paths to test (type 'quit' to exit):")
while True:
    img_path = input("\nImage path: ").strip()
    if img_path.lower() == 'quit':
        break
    if os.path.exists(img_path):
        predicted = predict_image(img_path)
        print(f"Predicted text: {predicted}")
    else:
        print("Image not found!")