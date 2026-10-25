import cv2
from ultralytics import YOLO
from track import VIDEO_PATH, MODEL_PATH

FRAME_IDX = 304   # any frame from the video

cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
ok, img = cap.read()
cap.release()

model = YOLO(MODEL_PATH)
print(f"{'imgsz':>6} {'conf':>6} {'detections':>11}")
for imgsz in [640, 1280, 1920]:
    for conf in [0.25, 0.10, 0.05]:
        res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        print(f"{imgsz:>6} {conf:>6.2f} {len(res.boxes):>11}")