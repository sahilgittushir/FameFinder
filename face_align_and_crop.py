import os
import cv2

# Input and output folders
INPUT_DIR = "images"
OUTPUT_DIR = "images_aligned"
IMAGE_SIZE = 128  # Resize cropped faces to 128x128

# Load OpenCV DNN-based face detector
face_proto = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(face_proto)

def align_and_crop_face(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) != 1:
        return None  # skip if not exactly one face

    (x, y, w, h) = faces[0]
    
    # Add a margin around the face box
    margin = 0.3
    x_margin = int(w * margin)
    y_margin = int(h * margin)

    x1 = max(0, x - x_margin)
    y1 = max(0, y - y_margin)
    x2 = min(img.shape[1], x + w + x_margin)
    y2 = min(img.shape[0], y + h + y_margin)

    face_img = img[y1:y2, x1:x2]
    face_img = cv2.resize(face_img, (IMAGE_SIZE, IMAGE_SIZE))
    return face_img

def process_all_images():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for celeb in os.listdir(INPUT_DIR):
        input_path = os.path.join(INPUT_DIR, celeb)
        output_path = os.path.join(OUTPUT_DIR, celeb)
        os.makedirs(output_path, exist_ok=True)

        count = 0
        for file in os.listdir(input_path):
            img_path = os.path.join(input_path, file)
            aligned_face = align_and_crop_face(img_path)
            if aligned_face is not None:
                save_path = os.path.join(output_path, f"{celeb}_{count}.jpg")
                cv2.imwrite(save_path, aligned_face)
                count += 1

        print(f"[✅] {celeb}: Saved {count} aligned images.")

if __name__ == "__main__":
    process_all_images()
