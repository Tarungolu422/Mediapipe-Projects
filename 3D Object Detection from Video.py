import cv2
import mediapipe as mp
import numpy as np

mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(r"C:\Users\Tarun\Downloads\4380323-hd_1080_1920_30fps.mp4")

objectron = mp_objectron.Objectron(
    static_image_mode=False,
    max_num_objects=5,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.70,
    model_name='Shoe'
)

# Fullscreen
cv2.namedWindow("MediaPipe Objectron", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("MediaPipe Objectron", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Monitor resolution
SCREEN_W, SCREEN_H = 1920, 1080


def letterbox_resize(frame, target_w, target_h):
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    # Create black background
    output = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    # Center the resized frame
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    output[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return output


while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = objectron.process(rgb)

    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if results.detected_objects:
        for detected_object in results.detected_objects:
            mp_drawing.draw_landmarks(image,
                                      detected_object.landmarks_2d,
                                      mp_objectron.BOX_CONNECTIONS)
            mp_drawing.draw_axis(image,
                                 detected_object.rotation,
                                 detected_object.translation)

    # 🔥 FIX DISTORTION: Letterbox resize (no stretching)
    display = letterbox_resize(image, SCREEN_W, SCREEN_H)

    cv2.imshow("MediaPipe Objectron", display)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
