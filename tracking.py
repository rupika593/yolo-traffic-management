
import os
import cv2
import pandas as pd
from datetime import datetime
from ultralytics import YOLO

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(BASE_DIR, "results", "traffic.mp4")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CSV_PATH = os.path.join(DATA_DIR, "tracking.csv")
OUTPUT_VIDEO = os.path.join(RESULTS_DIR, "tracked_video.mp4")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# 2. CHECK VIDEO
# ==========================================

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}\n"
        "Place traffic.mp4 inside the results folder."
    )

# ==========================================
# 3. LOAD YOLO MODEL
# ==========================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

# COCO vehicle class IDs
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# ==========================================
# 4. OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if not fps or fps <= 0:
    fps = 25

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# ==========================================
# 5. TRACKING DATA
# ==========================================

records = []

asset_ids = {}
next_asset_number = 1

frame_number = 0

print("Starting YOLO vehicle tracking...")

# ==========================================
# 6. PROCESS VIDEO
# ==========================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.35,
        verbose=False
    )

    annotated_frame = frame.copy()

    for result in results:

        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:

            class_id = int(box.cls[0])

            if class_id not in VEHICLE_CLASSES:
                continue

            confidence = float(box.conf[0])

            if box.id is None:
                continue

            track_id = int(box.id[0])

            if track_id not in asset_ids:

                asset_ids[track_id] = (
                    f"A{next_asset_number:03d}"
                )

                next_asset_number += 1

            asset_id = asset_ids[track_id]

            asset_type = VEHICLE_CLASSES[class_id]

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            timestamp = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            records.append({
                "timestamp": timestamp,
                "frame": frame_number,
                "track_id": track_id,
                "asset_id": asset_id,
                "asset_type": asset_type,
                "confidence": round(confidence, 4),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

            # Draw detection box
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = (
                f"{asset_id} | {asset_type} "
                f"| {confidence:.2f}"
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

    writer.write(annotated_frame)

    if frame_number % 50 == 0:
        print(
            f"Processed {frame_number}/{total_frames} frames"
        )

# ==========================================
# 7. RELEASE VIDEO RESOURCES
# ==========================================

cap.release()
writer.release()

# ==========================================
# 8. SAVE CSV
# ==========================================

columns = [
    "timestamp",
    "frame",
    "track_id",
    "asset_id",
    "asset_type",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2"
]

df = pd.DataFrame(records, columns=columns)

try:
    df.to_csv(CSV_PATH, index=False)
except PermissionError:
    raise PermissionError(
        "Close tracking.csv in Excel or another program, "
        "then run tracking.py again."
    )

# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n================================")
print("YOLO TRACKING COMPLETED")
print("================================")

print("Total detection records:", len(df))
print("Unique vehicles:", df["asset_id"].nunique())

if not df.empty:
    print("\nVehicle statistics:")
    print(df["asset_type"].value_counts())

print("\nCSV saved:", CSV_PATH)
print("Video saved:", OUTPUT_VIDEO)

print("\nYou can now run dashboard.py")
