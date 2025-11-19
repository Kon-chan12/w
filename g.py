from ultralytics import YOLO
import cv2
import winsound
from datetime import datetime

# โหลด YOLOv8 รุ่นเล็ก
model = YOLO("yolov8n.pt")

# เปิดเว็บแคม
cap = cv2.VideoCapture(0)

detected_ids = set()
vehicle_count = 0

# ให้ระบบนับเฉพาะ "รถ"
vehicle_classes = ["car", "truck", "bus", "motorbike"]

def beep():
    winsound.Beep(1200, 200)  # ความถี่, ความยาวเสียง (ms)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจจับพร้อมติดตามวัตถุ
    results = model.track(frame, persist=True, verbose=False)

    # แสดงภาพพร้อมกรอบวัตถุ
    annotated = results[0].plot()

    # ถ้ามีข้อมูลการ track
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy()

        for box, cls, tid in zip(boxes, class_ids, track_ids):
            class_name = model.names[int(cls)]

            # นับเฉพาะรถเท่านั้น
            if class_name in vehicle_classes:

                if tid not in detected_ids:
                    detected_ids.add(tid)
                    vehicle_count += 1

                    # Timestamp
                    ts = datetime.now().strftime("%H:%M:%S")
                    print(f"Car detected at: {ts}")

                    # เสียงเตือน
                    beep()

                    # แสดง Timestamp บนหน้าจอ
                    cv2.putText(annotated, f"Time: {ts}",
                                (30, 90), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 255, 255), 2)

    # แสดงจำนวนรถทั้งหมด
    cv2.putText(annotated, f"Cars: {vehicle_count}",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 0), 3)

    cv2.imshow("TimeStamp Car Detection", annotated)

    # กด q เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
