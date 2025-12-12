import tkinter as tk
from tkinter import messagebox, font as tkfont
import cv2
from PIL import Image, ImageTk
import pickle
import numpy as np
from numpy import asarray, expand_dims
from mtcnn import MTCNN
from keras_facenet import FaceNet
from deep_sort_realtime.deepsort_tracker import DeepSort

with open("5000.pkl", "rb") as myfile:
    database = pickle.load(myfile)

detector = MTCNN()
facenet_model = FaceNet()
deepsort = DeepSort(max_age=30, nn_budget=100, nms_max_overlap=1.0, embedder_gpu=True)

trackers = {}
next_tracker_id = 0
cap = None
running = False
frame_count = 0

def create_tracker():
    return cv2.TrackerKCF_create()

def recognize_and_draw(frame):
    global frame_count
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    detections = []

    if frame_count%10 == 0 or not trackers:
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
            
            detections.append(([x, y, x + width, y + height], 1.0, identity))

    if detections:
        tracks = deepsort.update_tracks(detections, frame=frame)
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            ltrb = track.to_ltrb()  
            bbox = [int(coord) for coord in ltrb]
            x1, y1, x2, y2 = bbox
            identity = track.get_det_class()  

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, identity, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    frame_count += 1
    return frame

def start_camera():
    global cap, running, frame_count
    if not running:
        cap = cv2.VideoCapture(1)
        running = True
        frame_count = 0
        show_frame()

def show_frame():
    global running, frame_count
    if running:
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            frame = recognize_and_draw(frame)
            frame_count += 1

            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            img = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=img)
            display1.imgtk = imgtk
            display1.configure(image=imgtk)

        display1.after(10, show_frame)
    else:
        display1.config(image='')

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
root.title("Face Detection, Recognition, and Tracking System")
root.geometry("800x600")
root.configure(bg='black')
customFont = tkfont.Font(family="Helvetica", size=12)

frame = tk.Frame(root, bg='gray')
frame.grid(row=0, column=0, columnspan=3, padx=10, pady=10, sticky="nsew")

display1 = tk.Label(frame)
display1.pack(padx=10, pady=10, expand=True, fill=tk.BOTH)



button_frame = tk.Frame(root, bg='black')
button_frame.grid(row=2, column=0, columnspan=3, pady=(0, 10), sticky="ew")

start_button = tk.Button(button_frame, text="Start Camera", command=start_camera, font=customFont, bg='blue', fg='white')
start_button.pack(side=tk.LEFT, padx=5)

stop_button = tk.Button(button_frame, text="Stop Camera", command=stop_camera, font=customFont, bg='red', fg='white')
stop_button.pack(side=tk.LEFT, padx=5)

exit_button = tk.Button(button_frame, text="Exit", command=exit_app, font=customFont, bg='green', fg='white')
exit_button.pack(side=tk.LEFT, padx=5)

root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(0, weight=1)

root.mainloop()
