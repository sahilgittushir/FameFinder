# 🚀 FameFinder UI

A sleek, responsive frontend built with **React** and **TailwindCSS** to identify celebrities using face recognition. Just upload an image, and FameFinder will do the magic!

---

## ✨ Features

- 📸 Upload and preview image instantly
- 🔍 Predict button to run inference
- 📊 Displays top matching celebrities with confidence scores
- 💻 Clean, modern, mobile-responsive interface
- 🌈 Gradient UI with animated buttons

---

## 🖼️ UI Snapshot

<img src="./ui_snapshot.jpg" alt="FameFinder UI" width="700"/>

---

## 🔧 Tech Stack

- **React.js** (Vite)
- **TailwindCSS**
- **Axios** (for backend API integration)
- **Heroicons** (for visuals)

---

## 🧠 Backend Integration

This UI connects to a Python FastAPI backend which performs face recognition using a deep learning model. Upload an image → get predictions like `ms_dhoni: 72%`, `sundar_pichai: 15%`, etc.

---

## 📁 Folder Structure

```
ui/
├── public/
│   └── favicon.svg
├── src/
│   ├── assets/
│   ├── components/
│   │   └── FileUpload.jsx
│   ├── App.jsx
│   └── main.jsx
├── index.html
└── tailwind.config.js
```

---

## 🚀 How to Run

```bash
cd ui
npm install
npm run dev
```

---

## 📬 Feedback

Have suggestions or want to contribute? Feel free to open an issue or pull request. Let’s build FameFinder together!

---

> ⚠️ Note: This UI requires the backend running locally at `http://localhost:5000` for predictions.
