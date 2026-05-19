import cv2
import os
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace

# ============================================
# LOAD YOLO MODEL
# ============================================
model = YOLO("yolov8n.pt")

# ============================================
# LOAD FACE DETECTOR
# ============================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ============================================
# DATABASE PATH
# ============================================
database_path = "database"

# ============================================
# LOAD DATABASE EMBEDDINGS
# ============================================
known_embeddings = []

print("Loading database...")

for file in os.listdir(database_path):

    if file.endswith(".jpg") or file.endswith(".png"):

        image_path = os.path.join(database_path, file)

        person_name = os.path.splitext(file)[0]

        try:

            embedding = DeepFace.represent(
                img_path=image_path,
                model_name="VGG-Face",
                enforce_detection=False
            )[0]["embedding"]

            known_embeddings.append(
                (
                    person_name,
                    np.array(embedding)
                )
            )

            print(f"Loaded: {person_name}")

        except Exception as e:

            print(f"Error loading {person_name}: {e}")

print("Database loaded successfully!")

# ============================================
# OPEN CAMERA
# ============================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot open camera")
    exit()

# ============================================
# MAIN LOOP
# ============================================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    # ============================================
    # RESIZE FRAME
    # ============================================
    frame = cv2.resize(frame, (800, 600))

    # ============================================
    # YOLO PERSON DETECTION
    # ============================================
    results = model(frame)

    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])

            # PERSON CLASS = 0
            if cls == 0:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                # PERSON RECTANGLE
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

    # ============================================
    # FACE DETECTION
    # ============================================
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    # ============================================
    # FACE RECOGNITION
    # ============================================
    for (x, y, w, h) in faces:

        # EXTRACT FACE
        face = frame[y:y+h, x:x+w]

        # DEFAULT NAME
        name = "Unknown"

        # LARGE INITIAL DISTANCE
        best_distance = 999

        try:

            # ============================================
            # CREATE EMBEDDING FOR CURRENT FACE
            # ============================================
            query_embedding = DeepFace.represent(
                img_path=face,
                model_name="VGG-Face",
                enforce_detection=False
            )[0]["embedding"]

            query_embedding = np.array(query_embedding)

            # ============================================
            # COMPARE WITH DATABASE
            # ============================================
            for person_name, db_embedding in known_embeddings:

                distance = np.linalg.norm(
                    query_embedding - db_embedding
                )

                print(person_name, distance)

                # LOWER DISTANCE = BETTER MATCH
                if distance < 0.9 and distance < best_distance:

                    best_distance = distance
                    name = person_name

        except Exception as e:

            print("Recognition error:", e)

        # ============================================
        # DRAW FACE RECTANGLE
        # ============================================
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # ============================================
        # DISPLAY NAME
        # ============================================
        cv2.putText(
            frame,
            name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    # ============================================
    # SHOW WINDOW
    # ============================================
    cv2.imshow(
        "University Recognition System",
        frame
    )

    # ============================================
    # PRESS Q TO EXIT
    # ============================================
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================================
# CLEANUP
# ============================================
cap.release()
cv2.destroyAllWindows()