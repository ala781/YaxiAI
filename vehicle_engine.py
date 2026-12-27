
import cv2
import time
from ultralytics import YOLO

class YaxiVehicleEngine:

    VEHICLE_CLASSES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.vehicle_ids = set()
        self.total_vehicles = 0

    def process_frame(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(self.VEHICLE_CLASSES.keys()),
            conf=0.35,
            verbose=False
        )

        annotated = frame.copy()
        current_vehicles = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes

            for box in boxes:
                if box.id is None:
                    continue

                track_id = int(box.id[0])
                class_id = int(box.cls[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                vehicle_type = self.VEHICLE_CLASSES.get(
                    class_id, "vehicle"
                )

                if track_id not in self.vehicle_ids:
                    self.vehicle_ids.add(track_id)
                    self.total_vehicles += 1

                # Green vehicle tracking box
                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = f"ID {track_id} | {vehicle_type}"

                cv2.putText(
                    annotated,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                current_vehicles.append({
                    "id": track_id,
                    "type": vehicle_type,
                    "box": [x1, y1, x2, y2]
                })

        return {
            "frame": annotated,
            "total_vehicles": self.total_vehicles,
            "vehicles": current_vehicles
        }
