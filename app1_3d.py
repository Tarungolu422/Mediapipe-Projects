import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tempfile
from PIL import Image

mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils


# ------------------------- STREAMLIT UI -------------------------
st.set_page_config(page_title="3D Object Detection", layout="wide")
st.title("🔷 3D Object Detection using MediaPipe Objectron")
st.write("Detect 3D bounding boxes from images or videos.")


# ------------------------- SIDEBAR OPTIONS -------------------------
st.sidebar.header("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "Model Type",
    ["Cup", "Shoe", "Chair", "Camera"]   # ✔ Valid names
)

max_objects = st.sidebar.slider("Max Objects", 1, 10, 5)
min_det_conf = st.sidebar.slider("Min Detection Confidence", 0.1, 1.0, 0.4)
min_track_conf = st.sidebar.slider("Min Tracking Confidence (video)", 0.1, 1.0, 0.7)

mode = st.sidebar.radio("Choose Input Type", ["Image", "Video"])


# ------------------------- LETTERBOX RESIZE -------------------------
def letterbox_resize(frame, target_w, target_h):
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    output = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    output[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return output


# ------------------------- IMAGE MODE -------------------------
if mode == "Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image)

        st.image(image_np, caption="Uploaded Image", use_container_width=True)

        with mp_objectron.Objectron(
                static_image_mode=True,
                max_num_objects=max_objects,
                min_detection_confidence=min_det_conf,
                model_name=model_name  # ✔ Keep proper case
        ) as objectron:

            results = objectron.process(image_np)

            if not results.detected_objects:
                st.warning("No 3D objects detected.")
            else:
                annotated = image_np.copy()
                for detected_object in results.detected_objects:
                    mp_drawing.draw_landmarks(
                        annotated,
                        detected_object.landmarks_2d,
                        mp_objectron.BOX_CONNECTIONS)

                    mp_drawing.draw_axis(
                        annotated,
                        detected_object.rotation,
                        detected_object.translation)

                st.image(annotated, caption="Detected 3D Object", use_container_width=True)


# ------------------------- VIDEO MODE -------------------------
if mode == "Video":
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if uploaded_video is not None:
        # Save video temporarily
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(uploaded_video.read())

        cap = cv2.VideoCapture(temp_file.name)

        stframe = st.empty()

        with mp_objectron.Objectron(
                static_image_mode=False,
                max_num_objects=max_objects,
                min_detection_confidence=min_det_conf,
                min_tracking_confidence=min_track_conf,
                model_name=model_name  # ✔ Correct model name
        ) as objectron:

            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = objectron.process(rgb)
                output_frame = frame.copy()

                if results.detected_objects:
                    for detected_object in results.detected_objects:
                        mp_drawing.draw_landmarks(
                            output_frame,
                            detected_object.landmarks_2d,
                            mp_objectron.BOX_CONNECTIONS)

                        mp_drawing.draw_axis(
                            output_frame,
                            detected_object.rotation,
                            detected_object.translation)

                # Convert for Streamlit
                output_frame = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)
                output_frame = letterbox_resize(output_frame, 900, 600)

                stframe.image(output_frame, channels="RGB", use_container_width=True)

            cap.release()

        st.success("Video Processing Completed ✔️")
