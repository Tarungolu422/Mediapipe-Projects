import streamlit as st
import cv2
import mediapipe as mp
import time

st.set_page_config(page_title="MediaPipe Multi Demo", layout="wide")
st.title("🎥 MediaPipe Detection – All in One App")

# ----------------------------------------------------------
# Initialize MediaPipe modules
# ----------------------------------------------------------
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
mp_holistic = mp.solutions.holistic

# ----------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------
st.sidebar.header("Select Mode")
mode = st.sidebar.selectbox(
    "Choose Detection Mode",
    (
        "Face + Hand Landmarks (Holistic)",
        "Hand Landmarks Detection",
        "Instant Motion Tracking"
    )
)

run = st.sidebar.checkbox("Start Camera")
FRAME_WINDOW = st.image([])

# ----------------------------------------------------------
# CAMERA PROCESSING
# ----------------------------------------------------------
cap = None

def start_camera():
    return cv2.VideoCapture(0)

# ----------------------------------------------------------
# MODE 1: FACE + HAND (Holistic)
# ----------------------------------------------------------
def holistic_detection():
    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        cap = start_camera()

        prev_time = 0
        while run:
            ret, frame = cap.read()
            if not ret:
                st.write("❌ Camera not found")
                break

            frame = cv2.resize(frame, (800, 600))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Face Mesh
            if results.face_landmarks:
                mp_drawing.draw_landmarks(
                    img, results.face_landmarks,
                    mp_holistic.FACEMESH_CONTOURS
                )

            # Hands
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    img, results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    img, results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )

            # FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
            prev_time = curr_time

            cv2.putText(img, f"{int(fps)} FPS", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            FRAME_WINDOW.image(img, channels="BGR")

        cap.release()

# ----------------------------------------------------------
# MODE 2: HAND LANDMARKS
# ----------------------------------------------------------
def hand_detection():
    with mp_hands.Hands(max_num_hands=2) as hands:
        cap = start_camera()

        while run:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for handLM in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, handLM, mp_hands.HAND_CONNECTIONS
                    )

            FRAME_WINDOW.image(frame, channels="BGR")

        cap.release()

# ----------------------------------------------------------
# MODE 3: INSTANT MOTION TRACKING
# ----------------------------------------------------------
def instant_tracking():
    with mp_hands.Hands(max_num_hands=2) as hands:
        cap = start_camera()

        while run:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for mark in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, mark, mp_hands.HAND_CONNECTIONS
                    )

            FRAME_WINDOW.image(frame, channels="BGR")

        cap.release()

# ----------------------------------------------------------
# RUN SELECTED MODE
# ----------------------------------------------------------
if run:
    if mode == "Face + Hand Landmarks (Holistic)":
        holistic_detection()

    elif mode == "Hand Landmarks Detection":
        hand_detection()

    elif mode == "Instant Motion Tracking":
        instant_tracking()
else:
    st.warning("▶ Click 'Start Camera' to run detection.")
