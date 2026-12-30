
import cv2
import torch
import pandas as pd
from ultralytics import YOLO

torch.backends.mkldnn.enabled = False


video_path = r"G:\AI Pedestrian Detection\Input_Video\pedestrian_video.mp4"
excel_path = r"G:\AI Pedestrian Detection\pedestrian_detection_report.xlsx"


model = YOLO("yolov8n.pt")
print("YOLO model loaded successfully!")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video!")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

print("FPS:", fps)
print("Total Frames:", int(total_frames))


pedestrian_data = []

frame_number = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Video completed!")
        break

    frame_number += 1

    # Detect and track pedestrians
    results = model.track(
        frame,
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        verbose=False
    )

    result = results[0]
    boxes = result.boxes

    if boxes is not None and boxes.id is not None:

        tracking_ids = boxes.id.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        for person_id, box, confidence in zip(
            tracking_ids, coordinates, confidences
        ):

            x1, y1, x2, y2 = box

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            timestamp = (
                frame_number / fps if fps > 0 else 0
            )

            pedestrian_data.append({
                "Frame_Number": frame_number,
                "Timestamp_Seconds": round(timestamp, 2),
                "Person_ID": person_id,
                "Center_X": round(center_x, 2),
                "Center_Y": round(center_y, 2),
                "X1": round(x1, 2),
                "Y1": round(y1, 2),
                "X2": round(x2, 2),
                "Y2": round(y2, 2),
                "Confidence": round(confidence, 3)
            })

    # Display annotated video
    annotated_frame = result.plot()

    cv2.imshow(
        "Pedestrian Detection and Tracking",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


df = pd.DataFrame(pedestrian_data)


if not df.empty:

    unique_count = df["Person_ID"].nunique()

    summary = pd.DataFrame({
        "Metric": [
            "Total Detection Records",
            "Unique Tracking IDs Observed"
        ],
        "Value": [
            len(df),
            unique_count
        ]
    })

else:

    summary = pd.DataFrame({
        "Metric": [
            "Total Detection Records",
            "Unique Tracking IDs Observed"
        ],
        "Value": [0, 0]
    })



person_directions = []

if not df.empty:

    for person_id, group in df.groupby("Person_ID"):

        group = group.sort_values("Frame_Number")

        # First and last recorded positions
        first_position = group.iloc[0]
        last_position = group.iloc[-1]

        dx = (
            last_position["Center_X"]
            - first_position["Center_X"]
        )

        dy = (
            last_position["Center_Y"]
            - first_position["Center_Y"]
        )


        if max(abs(dx), abs(dy)) < 30:
            direction = "Stationary / Unclear"

        elif abs(dx) > abs(dy) * 1.2:

            if dx > 0:
                direction = "Left to Right"
            else:
                direction = "Right to Left"

        elif abs(dy) > abs(dx) * 1.2:

            if dy > 0:
                direction = "Top to Bottom"
            else:
                direction = "Bottom to Top"

        else:
            direction = "Diagonal / Unclear"

        person_directions.append({
            "Person_ID": person_id,
            "Start_X": round(first_position["Center_X"], 2),
            "Start_Y": round(first_position["Center_Y"], 2),
            "End_X": round(last_position["Center_X"], 2),
            "End_Y": round(last_position["Center_Y"], 2),
            "Movement_X": round(dx, 2),
            "Movement_Y": round(dy, 2),
            "Direction": direction
        })


direction_df = pd.DataFrame(person_directions)
# Add Direction column to Pedestrian Details

if not df.empty and not direction_df.empty:

    direction_mapping = direction_df.set_index(
        "Person_ID"
    )["Direction"]

    df["Direction"] = df["Person_ID"].map(
        direction_mapping
    )

else:
    df["Direction"] = "Unknown"

print("Excel columns:", df.columns.tolist())


if not df.empty and not direction_df.empty:

    direction_mapping = dict(
        zip(
            direction_df["Person_ID"],
            direction_df["Direction"]
        )
    )
    print("Excel columns:", df.columns.tolist())
    df["Direction"] = df["Person_ID"].map(
        direction_mapping
    )


direction_labels = [
    "Left to Right",
    "Right to Left",
    "Top to Bottom",
    "Bottom to Top",
    "Stationary / Unclear",
    "Diagonal / Unclear"
]

if not direction_df.empty:

    direction_summary = (
        direction_df["Direction"]
        .value_counts()
        .reindex(direction_labels, fill_value=0)
        .rename_axis("Direction")
        .reset_index(name="Unique_Pedestrian_Count")
    )

else:

    direction_summary = pd.DataFrame({
        "Direction": direction_labels,
        "Unique_Pedestrian_Count": [0] * len(direction_labels)
    })


with pd.ExcelWriter(excel_path) as writer:

    df.to_excel(
        writer,
        sheet_name="Pedestrian_Details",
        index=False
    )

    summary.to_excel(
        writer,
        sheet_name="Movement_Summary",
        index=False
    )

    direction_df.to_excel(
        writer,
        sheet_name="Person_Directions",
        index=False
    )

    direction_summary.to_excel(
        writer,
        sheet_name="Direction_Summary",
        index=False
    )

print("Excel report created successfully!")

print(
    "Unique tracking IDs observed:",
    df["Person_ID"].nunique() if not df.empty else 0
)

print("\nDirection Summary:")
print(direction_summary.to_string(index=False))

print("\nSaved at:", excel_path)
print("Project processing completed!")