import streamlit as st
import cv2
from PIL import Image
import numpy as np
from numpy import asarray, expand_dims
import pickle
from mtcnn import MTCNN
from keras_facenet import FaceNet
import tempfile
from keras import backend as K


with open("5000.pkl", "rb") as myfile:
    database = pickle.load(myfile)

class FaceRecognition:
    def __init__(self):
        self.detector = MTCNN()
        self.facenet_model = FaceNet()
        self.trackers = {}
        self.next_tracker_id = 0
        self.frame_count = 0
        self.skip_frames = 0
        self.cap = None

    def create_tracker(self):
        return cv2.TrackerKCF_create()

    def recognize_and_draw(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces_detected = False
        
        if self.frame_count == 0 or not self.trackers:
            self.trackers.clear()
            results = self.detector.detect_faces(rgb_frame)
            for result in results:
                faces_detected = True
                x, y, width, height = result['box']
                x, y = abs(x), abs(y)
                face = rgb_frame[y:y+height, x:x+width]
                face = Image.fromarray(face)
                face = face.resize((160, 160))
                face = asarray(face)
                face = expand_dims(face, axis=0)
                signature = self.facenet_model.embeddings(face)
                min_dist = 100
                identity = 'Unknown'
                for key, value in database.items():
                    dist = np.linalg.norm(value - signature)
                    if dist < min_dist:
                        min_dist = dist
                        identity = key
                
                tracker = self.create_tracker()
                tracker.init(frame, (x, y, width, height))
                self.trackers[self.next_tracker_id] = (tracker, identity)
                self.next_tracker_id += 1

        for tracker_id, (tracker, identity) in list(self.trackers.items()):
            success, bbox = tracker.update(frame)
            if success:
                faces_detected = True
                x, y, w, h = map(int, bbox)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, identity, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                del self.trackers[tracker_id]
        
        return frame, faces_detected

    def process_frame(self, frame):
        frame = cv2.flip(frame, 1)
        frame, faces_detected = self.recognize_and_draw(frame)
        self.frame_count += 1

        if not faces_detected:
            self.skip_frames = 20

        return frame

    def start_camera(self):
        self.cap = cv2.VideoCapture(1)

    def start_video(self, file):
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(file.read())
        self.cap = cv2.VideoCapture(tfile.name)
        
def load_css(file_name):
    background_url = "1.png"  
    with open(file_name) as f:
        
        css = f.read().replace("url('1.png')", f"url('{background_url}')")
        st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)



def reset_keras():
    K.clear_session()
    print("Keras session cleared.")

def home_page():
    st.title("Face Detection, Recognition, and Tracking Application")
    load_css('style.css')
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Open Camera"):
            st.session_state.page = "camera"
            pass
    with col2:    
        if st.button("Import Video"):
            st.session_state.page = "video"
            pass

def camera_page(fr):
    st.title("Camera")
    load_css('style.css')
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Back to Home"):
            st.session_state.page = "home"
            return
    with col2:
        if st.session_state.get('start_camera', False) or st.button("Start Camera"):
            st.session_state.start_camera = True
            fr.start_camera()

    

    frame_slot = st.empty()

    if st.session_state.get('start_camera', False):
        while fr.cap and fr.cap.isOpened():
            ret, frame = fr.cap.read()
            if not ret:
                break
            frame = fr.process_frame(frame)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
            frame_slot.image(frame)

def video_page(fr):
    load_css('style.css')
    st.title("Import Video")
    if st.button("Back to Home"):
        st.session_state.page = "home"
        return
    
    upload_button = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    frame_slot = st.empty()

    if upload_button is not None:
        fr.start_video(upload_button)
        while fr.cap and fr.cap.isOpened():
            ret, frame = fr.cap.read()
            if not ret:
                break
            frame = fr.process_frame(frame)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
            frame_slot.image(frame)



def main():
    if "page" not in st.session_state:
        st.session_state.page = "home"

    fr = FaceRecognition()

    if st.session_state.page == "home":
        home_page()
    elif st.session_state.page == "camera":
        camera_page(fr)
    elif st.session_state.page == "video":
        video_page(fr)

if __name__ == "__main__":
    main()
