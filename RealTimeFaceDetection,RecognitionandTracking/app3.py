import tkinter as tk
from tkinter import messagebox, font as tkfont, filedialog
import cv2
from PIL import Image, ImageTk
import pickle
import numpy as np
from numpy import asarray, expand_dims
from mtcnn import MTCNN
from keras_facenet import FaceNet

with open("football3.pkl", "rb") as myfile:
    database = pickle.load(myfile)

detector = MTCNN()
facenet_model = FaceNet()

trackers = {}
next_tracker_id = 0
cap = None
running = False
frame_count = 0
skip_frames = 0  

def create_tracker():
    return cv2.TrackerKCF_create()

def recognize_and_draw(frame):
    global next_tracker_id, frame_count
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces_detected = False
    
    if frame_count == 0 or not trackers:
        trackers.clear()
        results = detector.detect_faces(rgb_frame)
        for result in results:
            faces_detected = True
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
            
            tracker = create_tracker()
            tracker.init(frame, (x, y, width, height))
            trackers[next_tracker_id] = (tracker, identity)
            next_tracker_id += 1

    for tracker_id, (tracker, identity) in list(trackers.items()):
        success, bbox = tracker.update(frame)
        if success:
            faces_detected = True
            x, y, w, h = map(int, bbox)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, identity, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            del trackers[tracker_id]
    
    return frame, faces_detected

def start_camera():
    global cap, running, frame_count
    if not running:
        cap = cv2.VideoCapture(1)
        running = True
        frame_count = 0
        show_frame()

def upload_video():
    global cap, running, frame_count
    if not running:
        video_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
        if video_path:
            cap = cv2.VideoCapture(video_path)
            running = True
            frame_count = 0
            show_frame()

def show_frame():
    global running, frame_count, skip_frames
    if running:
        ret, frame = cap.read()
        if ret:
            if skip_frames > 0:
                skip_frames -= 1
            else:
                frame = cv2.flip(frame, 1)
                frame, faces_detected = recognize_and_draw(frame)
                frame_count += 1

                # If no faces are detected, skip the next 5 frames
                if not faces_detected:
                    skip_frames = 20
                
                # Convert the frame to Tkinter compatible format
                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                display1.imgtk = imgtk
                display1.configure(image=imgtk)

            display1.after(10, show_frame)
        else:
            stop_camera()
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

upload_button = tk.Button(button_frame, text="Upload Video", command=upload_video, font=customFont, bg='green', fg='white')
upload_button.pack(side=tk.LEFT, padx=5)

stop_button = tk.Button(button_frame, text="Stop Camera", command=stop_camera, font=customFont, bg='red', fg='white')
stop_button.pack(side=tk.LEFT, padx=5)

exit_button = tk.Button(button_frame, text="Exit", command=exit_app, font=customFont, bg='green', fg='white')
exit_button.pack(side=tk.LEFT, padx=5)

root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(0, weight=1)

root.mainloop()
