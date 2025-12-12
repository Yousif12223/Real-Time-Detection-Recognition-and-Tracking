import cv2
import pickle
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from PIL import Image
from numpy import asarray, expand_dims

# Load the face database
with open("5000.pkl", "rb") as myfile:
    database = pickle.load(myfile)

detector = MTCNN()
facenet_model = FaceNet()

def recognize_and_draw(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(rgb_frame)
    for result in results:
        x, y, width, height = result['box']
        x, y = abs(x), abs(y)
        face = rgb_frame[y:y+height, x:x+width]
        face = Image.fromarray(face)
        face = face.resize((160, 160))
        face = asarray(face)
        face = expand_dims(face, axis=0)
        signature = facenet_model.embeddings(face)
        min_dist = 100
        identity = 'Unknown'
        for key, value in database.items():
            dist = np.linalg.norm(value - signature)
            if dist < min_dist:
                min_dist = dist
                identity = key
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(frame, identity, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

def open_camera():
    cap = cv2.VideoCapture(1) 
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        frame = recognize_and_draw(frame)
        cv2.imshow('Real-time Face Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('d'):
            break
    cap.release()
    cv2.destroyAllWindows()

def start_face_recognition():
    open_camera()