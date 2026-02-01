from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from sklearn.svm import SVC
import joblib
import time

app = Flask(__name__)

DATASET_DIR = "dataset"
MODEL_PATH = "auth_face_model.pkl"

# Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Global camera object
camera = None

# ---------------- Camera Management ----------------
def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("Cannot open webcam")
            return None
    return camera

def release_camera():
    global camera
    if camera and camera.isOpened():
        camera.release()
    camera = None
    try:
        cv2.destroyAllWindows()
    except:
        pass

def reset_camera():
    release_camera()
    return get_camera()

# ---------------- Enrollment ----------------
def enroll_user_webcam(username):
    os.makedirs(f'{DATASET_DIR}/{username}', exist_ok=True)
    cap = get_camera()
    if cap is None:
        return

    count = len(os.listdir(f'{DATASET_DIR}/{username}'))
    print("Press 'c' to capture 5 images | 'q' to quit")

    while True:
        if not cap.isOpened():
            break

        ret, frame = cap.read()
        if not ret:
            continue

        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (640,40), (0,0,0), -1)
        cv2.putText(overlay, "Press 'c' to capture 5 images | 'q' to quit",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Enrollment", overlay)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            for i in range(5):
                ret, frame = cap.read()
                if not ret:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                if len(faces) == 0:
                    print("No face detected. Try again.")
                    continue
                (x, y, w, h) = faces[0]
                face_img = gray[y:y+h, x:x+w]
                img_path = f'{DATASET_DIR}/{username}/{count}.jpg'
                cv2.imwrite(img_path, face_img)
                count += 1
                print(f"Saved: {img_path}")
                time.sleep(0.2)
            print("Captured 5 face images successfully!")

        elif key == ord('q'):
            break

    release_camera()

@app.route('/enroll', methods=['GET','POST'])
def enroll():
    if request.method == 'POST':
        user_name = request.form['username']
        reset_camera()  # Reset camera before enrollment
        enroll_user_webcam(user_name)
        release_camera()
        return f"User '{user_name}' enrolled successfully!"
    return render_template('index.html')

# ---------------- Train Model ----------------
@app.route('/train')
def train():
    X, y = [], []
    if not os.path.exists(DATASET_DIR):
        return "No dataset found. Enroll users first!"

    for label in os.listdir(DATASET_DIR):
        user_path = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(user_path):
            continue
        for img_name in os.listdir(user_path):
            img_path = os.path.join(user_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            resized = cv2.resize(img, (64,64))
            X.append(resized.flatten()/255.0)
            y.append(label)

    if len(X) == 0:
        return "No valid face images found. Enroll users first!"

    X, y = np.array(X), np.array(y)
    model = SVC(kernel='linear', probability=True)
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return "Model trained successfully!"

# ---------------- Live Authentication ----------------
@app.route('/authenticate')
def authenticate():
    if not os.path.exists(MODEL_PATH):
        return "Train the model first!"

    model = joblib.load(MODEL_PATH)
    cap = reset_camera()  # Reset camera before authentication
    if cap is None:
        return "Cannot access webcam."

    threshold = 0.6
    frame_buffer = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            name = "No Face Detected"
        else:
            (x, y, w, h) = faces[0]
            face_img = gray[y:y+h, x:x+w]
            resized = cv2.resize(face_img, (64,64))
            flattened = resized.flatten()/255.0
            frame_buffer.append(flattened)

            if len(frame_buffer) > 3:
                frame_buffer.pop(0)

            probs_sum = np.zeros(len(model.classes_))
            for f in frame_buffer:
                probs_sum += model.predict_proba([f])[0]
            avg_probs = probs_sum / len(frame_buffer)

            max_prob = max(avg_probs)
            pred_label = model.classes_[avg_probs.argmax()]
            name = pred_label if max_prob >= threshold else "Unknown User"

        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (640,40), (0,0,0), -1)
        cv2.putText(overlay, f"Authenticated: {name}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Live Authentication", overlay)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    release_camera()
    return "Authentication ended!"

# ---------------- Home ----------------
@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    # Keep debug=False to avoid camera conflicts
    app.run(debug=False)
