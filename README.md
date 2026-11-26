[object_tracking.py](https://github.com/user-attachments/files/35476800/object_tracking.py)
import cv2
from ultralytics import YOLO

# Load pre-trained YOLO model
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

# Check webcam
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

while True:

    # Read video frame
    ret, frame = cap.read()

    if not ret:
        break

    # Object detection and tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.5
    )

    # Draw bounding boxes and labels
    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            # Get coordinates
            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            # Get class name
            class_id = int(box.cls[0])
            label = model.names[class_id]

            # Get tracking ID
            track_id = -1

            if box.id is not None:
                track_id = int(box.id[0])

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display label and ID
            text = f"{label} ID: {track_id}"

            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Display output
    cv2.imshow("Object Detection and Tracking", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
[object_tracking.py](https://github.com/user-attachments/files/35476270/object_tracking.py)
# Real-Time-Object-Detection-and-Tracking-using-YOLOv8-OpenCV-and-ByteTrack.
Real-Time Object Detection and Tracking using YOLOv8, OpenCV, and ByteTrack.
