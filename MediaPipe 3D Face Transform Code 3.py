import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Initialize MediaPipe Face Mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5
)

drawing_spec = mp_drawing.DrawingSpec(thickness=1, color=(0, 255, 0))


# -------------------- FACE TRANSFORM FUNCTION --------------------
def transform_3d_face(image, landmarks, replacement_face):
    transformed_image = image.copy()
    h, w = image.shape[:2]

    # Get bounding box
    xmin, ymin, xmax, ymax = get_face_bbox(landmarks, (h, w))

    # Clamp values to stay within image range
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(w, xmax)
    ymax = min(h, ymax)

    # Skip if invalid bbox
    if xmax <= xmin or ymax <= ymin:
        return transformed_image

    # Region of Interest (ROI)
    roi = transformed_image[ymin:ymax, xmin:xmax]
    if roi.size == 0:
        return transformed_image

    # Resize replacement face to match ROI
    replacement_face_resized = cv2.resize(replacement_face, (roi.shape[1], roi.shape[0]))

    # Convert to RGB (remove alpha channel if present)
    replacement_face_rgb = replacement_face_resized[:, :, :3]

    # Create mask from grayscale
    mask = cv2.cvtColor(replacement_face_resized, cv2.COLOR_BGR2GRAY)
    mask = (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]

    # Blend safely
    blended = (roi * (1 - mask) + replacement_face_rgb * mask).astype(np.uint8)

    # Replace ROI in final image
    transformed_image[ymin:ymax, xmin:xmax] = blended

    return transformed_image


# -------------------- FACE BOUNDING BOX FUNCTION --------------------
def get_face_bbox(landmarks, image_shape):
    h, w = image_shape

    x_coordinates = [lm[0] * w for lm in landmarks]
    y_coordinates = [lm[1] * h for lm in landmarks]

    xmin = int(min(x_coordinates))
    ymin = int(min(y_coordinates))
    xmax = int(max(x_coordinates))
    ymax = int(max(y_coordinates))

    return xmin, ymin, xmax, ymax


# -------------------- MAIN PROGRAM --------------------
cap = cv2.VideoCapture(0)

# Capture one frame to use as replacement face
print("📸 Capturing replacement face... Look straight at camera!")
ret, replacement_face = cap.read()
replacement_face = cv2.flip(replacement_face, 1)

if not ret:
    print("❌ Failed to capture replacement face.")
    exit()

print("✔ Replacement face captured. Starting live face transform...")


while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    # Mirror view
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(image_rgb)

    transformed_image = image.copy()

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Convert face landmarks to (x,y,z)
            landmarks = [(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark]

            # Apply 3D face replacement
            transformed_image = transform_3d_face(transformed_image, landmarks, replacement_face)

            # Draw face mesh
            mp_drawing.draw_landmarks(
                transformed_image,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

    # Side-by-side display
    composite = np.hstack((replacement_face, transformed_image))

    cv2.imshow('MediaPipe 3D Face Transform', composite)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
