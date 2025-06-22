import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request, jsonify
from flask_cors import CORS
from model.predict_face import predict
import os

app = Flask(__name__)
CORS(app)  # Allow frontend to call backend

@app.route("/predict", methods=["POST"])
def predict_api():
    if "file" not in request.files:  # ✅ Key must match frontend
        return jsonify({"error": "No file uploaded"}), 400

    image = request.files["file"]
    path = "temp.jpg"
    image.save(path)

    results = predict(path)
    return jsonify({"prediction": results})  # ✅ Wrapped in 'prediction'

if __name__ == "__main__":
    app.run(debug=True)
