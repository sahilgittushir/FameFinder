# FameFinder

FameFinder is a state-of-the-art facial recognition project that classifies celebrities or famous personalities from an uploaded image using deep learning techniques. It combines a robust backend model with an elegant frontend for an intuitive user experience.

---

## 🚀 Features

- 🎯 **Celebrity Prediction**: Upload an image and get real-time predictions of which celebrity it most closely resembles.
- 📷 **Face Detection & Alignment**: Uses facial landmark detection and alignment for consistent and accurate results.
- 🧩 **Modular Architecture**: Neatly separated backend model, frontend UI, and server logic for maximum clarity and scalability.
- 🌈 **Beautiful UI**: Sleek and responsive React-based frontend for seamless user experience.
- 📊 **Confidence Scores**: Displays top predicted matches with confidence percentages.

---

## 🖼️ Project Snapshot

![FameFinder UI 1](UI_Image/UI_FF.png)

![FameFinder UI 2](UI_Image/UI_FFR.png)


---

## 🛠️ Tech Stack

| Component      | Technology       |
|----------------|------------------|
| Frontend       | React.js + Tailwind CSS |
| Backend        | Flask (Python)   |
| Model          | FaceNet / Dlib embeddings |
| Image Handling | OpenCV, PIL      |
| Data Format    | Aligned JPEG images of celebrities |

---

## 📁 Directory Structure

```
FameFinder/
├── images_aligned/         # Aligned training images
├── model/                  # Model training and prediction scripts
│   ├── famefinder_pipeline.ipynb
│   └── predict_face.py
├── server/                 # Flask backend API
│   └── app.py
├── test_images/            # Test images for predictions
├── ui/                     # React-based frontend application
├── UI_image/               # UI snapshot for README
│   └── UI_FF.png
├── face_align_and_crop.py  # Preprocessing script
├── data_collection.py      # Script for gathering image data
└── README.md
```

---

## 📦 Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/sahilgittushir/FameFinder.git
cd FameFinder
```

### 2. Setup Backend
```bash
cd server
pip install -r requirements.txt
python app.py
```

### 3. Setup Frontend
```bash
cd ../ui
npm install
npm start
```

### 4. Open your browser
Navigate to: [http://localhost:3000](http://localhost:3000)

---

![FameFinder UI 1](UI_Image/UI_FF1.png)

![FameFinder UI 2](UI_Image/UI_FF2.png)

## 📚 Future Improvements

- ✅ Add support for mobile responsiveness
- ✅ Deploy model on cloud (e.g. AWS/GCP)
- ✅ Add login/signup functionality
- ✅ Create RESTful API for multiple model options
- ✅ Upload batch photos for group predictions

---

## 💡 Inspiration

This project is inspired by the intersection of computer vision and human curiosity. FameFinder demonstrates how modern AI can interpret human faces and associate them with public figures using embeddings and similarity scores.

---

## 🤝 Contributions

Feel free to fork this repo, raise issues or submit PRs. All contributions are welcome!

---

## 🧑‍💻 Author

**Sahil Tushir**  
[GitHub](https://github.com/sahilgittushir)

---
