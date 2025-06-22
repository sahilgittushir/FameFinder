import joblib
import torch
import cv2
import numpy as np
from facenet_pytorch import InceptionResnetV1
import os

# Load model + label encoder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
svm = joblib.load(os.path.join(BASE_DIR, "famefinder_model.pkl"))
le = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

# Load FaceNet model
facenet = InceptionResnetV1(pretrained='vggface2').eval()

def get_embedding(image_path):
    print(f"📂 Reading image from: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image not found: {image_path}")

    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (160, 160))
        tensor = torch.from_numpy(resized / 255.).float().permute(2, 0, 1).unsqueeze(0)
        embedding = facenet(tensor).detach().numpy().flatten()
        return embedding
    except Exception as e:
        raise RuntimeError(f"Failed to process image: {e}")

def predict(image_path, top_k=3):
    embedding = get_embedding(image_path)
    probs = svm.predict_proba([embedding])[0]
    top_indices = probs.argsort()[-top_k:][::-1]
    results = [(le.inverse_transform([i])[0], round(probs[i]*100, 2)) for i in top_indices]
    return results

# For command line testing (optional)
if __name__ == "__main__":
    test_path = "../test_images/virat K.jpeg"
    results = predict(test_path)
    for name, score in results:
        print(f"🔍 {name}: {score}% confidence")
