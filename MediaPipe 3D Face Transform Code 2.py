import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Initialize FaceMesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5
)

drawing_spec = mp_drawing.DrawingSpec(thickness=1, color=(0, 255, 0))

# Example 3D transformation: Scale 1.5x in x & y
transformation_matrix = np.array([
    [1.5, 0,   0],
    [0,   1.5, 0],
    [0,   0,   1]
], dtype=np.float32)


def transform_3d_face(image, landmarks):
    h, w = image.shape[:2]

    # Apply 3D transformation matrix
    transformed = np.matmul(landmarks, transformation_matrix.T)

    transformed_image = image.copy()

    # Draw transformed points
    for i in range(transformed.shape[0]):
        x, y, z = transformed[i]

        # Convert normalized → pixel
        px = int(np.clip(x, 0, 1) * w)
        py = int(np.clip(y, 0, 1) * h)

        cv2.circle(transformed_image, (px, py), 1, (255, 0, 0), -1)

    return transformed_image


# Start webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    output = frame.copy()

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Extract 468 faced mesh points
            landmarks = np.array(
                [(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark],
                dtype=np.float32
            )

            # Apply transformation
            transformed_face = transform_3d_face(output, landmarks)

            # Draw original face mesh
            mp_drawing.draw_landmarks(
                transformed_face,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

            output = transformed_face

    cv2.imshow("MediaPipe 3D Face Transform", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
