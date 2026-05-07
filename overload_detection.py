import os
import cv2
import csv
from ultralytics import YOLO

# =========================
# PATH SETUP
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "car_video.mp4")

# =========================
# MODEL
# =========================
model = YOLO("yolov8n.pt")

# =========================
# COCO IDS
# =========================
PERSON_ID = 0
CAR_ID = 2
MOTORBIKE_ID = 3
BUS_ID = 5
TRUCK_ID = 7

VEHICLE_MAP = {
    CAR_ID: "car",
    BUS_ID: "bus",
    TRUCK_ID: "truck",
    MOTORBIKE_ID: "motorbike"
}

CAPACITY = {
    "car": 4,
    "bus": 40,
    "truck": 3,
    "motorbike": 2
}

# =========================
# VIDEO
# =========================
cap = cv2.VideoCapture(VIDEO_PATH)

# =========================
# CSV OUTPUT
# =========================
results_file = open("predictions.csv", "w", newline="")
writer = csv.writer(results_file)

writer.writerow([
    "frame",
    "vehicle_type",
    "vehicle_id",
    "person_count",
    "status"
])

frame_id = 0

# =========================
# TRACKING STORAGE
# =========================
vehicle_tracks = {}

# =========================
# PROCESS VIDEO
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # 🔥 TRACKING ENABLED
    results = model.track(frame, persist=True, conf=0.4, verbose=False)[0]

    persons = []
    vehicles = []

    # =========================
    # PARSE DETECTIONS
    # =========================
    for box in results.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0]

        track_id = int(box.id[0]) if box.id is not None else None

        # PERSONS
        if cls == PERSON_ID:
            persons.append((track_id, x1, y1, x2, y2))

        # VEHICLES
        if cls in VEHICLE_MAP:
            vehicles.append((track_id, cls, x1, y1, x2, y2))

    # =========================
    # PROCESS VEHICLES
    # =========================
    for v_id, v_cls, vx1, vy1, vx2, vy2 in vehicles:

        vehicle_type = VEHICLE_MAP[v_cls]
        limit = CAPACITY[vehicle_type]

        # Store vehicle ID
        if v_id is None:
            continue

        # =========================
        # COUNT UNIQUE PEOPLE (TRACKED)
        # =========================
        inside_people = set()

        for p_id, px1, py1, px2, py2 in persons:

            if p_id is None:
                continue

            pcx = (px1 + px2) / 2
            pcy = (py1 + py2) / 2

            if vx1 <= pcx <= vx2 and vy1 <= pcy <= vy2:
                inside_people.add(p_id)

        count = len(inside_people)
        overloaded = count > limit

        # =========================
        # SAVE CSV
        # =========================
        writer.writerow([
            frame_id,
            vehicle_type,
            v_id,
            count,
            "OVERLOADED" if overloaded else "OK"
        ])

        # =========================
        # DRAW
        # =========================
        color = (0, 0, 255) if overloaded else (0, 255, 0)

        cv2.rectangle(frame,
                      (int(vx1), int(vy1)),
                      (int(vx2), int(vy2)),
                      color, 2)

        label = f"{vehicle_type.upper()} ID:{v_id} | {count}/{limit}"

        cv2.putText(frame,
                    label,
                    (int(vx1), int(vy1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

    # =========================
    # DISPLAY
    # =========================
    cv2.imshow("Improved Overload Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
results_file.close()
cap.release()
cv2.destroyAllWindows()