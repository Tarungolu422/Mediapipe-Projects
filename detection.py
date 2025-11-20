import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import time

st.set_page_config(page_title="MediaPipe Detection Suite", layout="wide")
st.title("🎯 MediaPipe Detection Suite — All 3 Models in One")

# ---------------- Sidebar UI ----------------
st.sidebar.header("Select Detection Mode")
mode = st.sidebar.selectbox(
    "Choose Mode",
    (
        "Face Detection (Webcam)",
        "Full Body Pose Tracking (BlazePose Webcam)",
        "Pose Landmark Detection (Image Upload)"
    )
)

start = st.sidebar.button("Start Webcam")
stop = st.sidebar.button("Stop Webcam")

FRAME_WINDOW = st.image([])

# Store states
if "cap" not in st.session_state:
    st.session_state.cap = None
if "running" not in st.session_state:
    st.session_state.running = False


# --------------------------------------------------------
# Helper Functions
# --------------------------------------------------------
def open_camera():
    cap = cv2.VideoCapture(0)
    return cap


def close_camera():
    if st.session_state.cap:
        st.session_state.cap.release()
        st.session_state.cap = None
    st.session_state.running = False


# --------------------------------------------------------
# MODE 1 — FACE DETECTION (Webcam)
# --------------------------------------------------------
def face_detection_mode():
    mp_face_detection = mp.solutions.face_detection
    mp_drawing = mp.solutions.drawing_utils

    cap = open_camera()
    st.session_state.cap = cap
    st.session_state.running = True

    with mp_face_detection.FaceDetection(
        min_detection_confidence=0.5
    ) as face_detector:

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("Webcam not working")
                close_camera()
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = face_detector.process(rgb)

            if results.detections:
                for detect in results.detections:
                    mp_drawing.draw_detection(frame, detect)

            FRAME_WINDOW.image(frame, channels="BGR")
            time.sleep(0.01)


# --------------------------------------------------------
# MODE 2 — FULL BODY POSE TRACKING (BlazePose Webcam)
# --------------------------------------------------------
def blaze_pose_mode():
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    cap = open_camera()
    st.session_state.cap = cap
    st.session_state.running = True

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("Webcam not working")
                close_camera()
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = pose.process(rgb)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )

            FRAME_WINDOW.image(frame, channels="BGR")
            time.sleep(0.01)


# --------------------------------------------------------
# MODE 3 — POSE LANDMARK DETECTION (Image Upload)
# --------------------------------------------------------
def pose_image_mode():
    st.subheader("Upload an Image for Pose Landmark Detection")

    img_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if img_file:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        mp_pose = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils

        with mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=True
        ) as pose:

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            annotated = image.copy()
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    annotated, results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                )

        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))


# --------------------------------------------------------
# MAIN EXECUTION LOGIC
# --------------------------------------------------------
if start:
    if mode == "Face Detection (Webcam)":
        face_detection_mode()

    elif mode == "Full Body Pose Tracking (BlazePose Webcam)":
        blaze_pose_mode()

elif mode == "Pose Landmark Detection (Image Upload)":
    pose_image_mode()

# Stop webcam
if stop:
    close_camera()
    st.success("Webcam stopped.")
