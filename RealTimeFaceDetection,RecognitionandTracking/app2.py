import tkinter as tk
from tkinter import Label, messagebox, font as tkfont
import cv2
from PIL import Image, ImageTk
import pickle
import numpy as np
from numpy import asarray, expand_dims
from mtcnn import MTCNN
from keras_facenet import FaceNet

with open("5000.pkl", "rb") as myfile:
    database = pickle.load(myfile)

detector = MTCNN()
facenet_model = FaceNet()

cap = None
running = False

def start_camera():
    global cap, running
    if not running:
        cap = cv2.VideoCapture(1)
        running = True
        show_frame()

def show_frame():
    global running
    if running:
        _, frame = cap.read()
        frame = cv2.flip(frame, 1)

        # Face detection and recognition
        result = detector.detect_faces(frame)
        if result:
            x1, y1, width, height = result[0]['box']
            x1, y1 = abs(x1), abs(y1)
            x2, y2 = x1 + width, y1 + height
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Draw rectangle around the face
            
            face_image = frame[y1:y2, x1:x2]
            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            face_image = Image.fromarray(face_image)
            face_image = face_image.resize((160, 160))
            face_image = asarray(face_image)
            face_image = expand_dims(face_image, axis=0)
            signature = facenet_model.embeddings(face_image)
            min_dist = 100
            identity = 'Unknown'
            for key, value in database.items():
                dist = np.linalg.norm(value - signature)
                if dist < min_dist:
                    min_dist = dist
                    identity = key
            name_label.config(text=identity)
        else:
            name_label.config(text="No Face Detected")

        # Convert the frame to Tkinter compatible format
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        img = Image.fromarray(cv2image)
        imgtk = ImageTk.PhotoImage(image=img)
        display1.imgtk = imgtk
        display1.configure(image=imgtk)
        display1.after(10, show_frame)
    else:
        display1.config(image='')
        name_label.config(text="No Face Detected")

def stop_camera():
    global cap, running
    if running:
        running = False
        cap.release()
        cv2.destroyAllWindows()

def exit_app():
    if messagebox.askokcancel("Quit", "Do you want to quit?"):
        stop_camera()
        root.destroy()

root = tk.Tk()
root.title("Face Detection and Recognition")

# Styling
root.configure(bg='black')
customFont = tkfont.Font(family="Helvetica", size=12)

frame = tk.Frame(root, bg='gray')
frame.pack(padx=10, pady=10)

display1 = tk.Label(frame)
display1.pack(padx=10, pady=10)

name_label = tk.Label(root, text="No Face Detected", font=("Arial", 20), bg='black', fg='white')
name_label.pack(pady=(10, 20))

button_frame = tk.Frame(root, bg='black')
button_frame.pack(pady=(0, 10))

start_button = tk.Button(button_frame, text="Start Camera", command=start_camera, font=customFont, bg='blue', fg='white')
start_button.pack(side=tk.LEFT, padx=5)

stop_button = tk.Button(button_frame, text="Stop Camera", command=stop_camera, font=customFont, bg='red', fg='white')
stop_button.pack(side=tk.LEFT, padx=5)

exit_button = tk.Button(button_frame, text="Exit", command=exit_app, font=customFont, bg='green', fg='white')
exit_button.pack(side=tk.LEFT, padx=5)

root.mainloop()
