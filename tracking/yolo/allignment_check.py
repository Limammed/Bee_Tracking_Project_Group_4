import cv2
import numpy as np

# ---------- SETTINGS ----------
IMAGE_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\continuous_bee_dataset\images\M01C02_final_mp4-0000_jpg.rf.2zxoE0vPe5oXpVgtlrao.jpg"
LABEL_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\continuous_bee_dataset\labels\M01C02_final_mp4-0000_jpg.rf.2zxoE0vPe5oXpVgtlrao.txt"
OUT_PATH   = "alignment_check.jpg"
# ------------------------------

img = cv2.imread(IMAGE_PATH)
if img is None:
    raise SystemExit(f"Could not read image: {IMAGE_PATH}")
H, W = img.shape[:2]
print(f"Image size: {W} x {H}")

count = 0
with open(LABEL_PATH) as f:
    for line in f:
        p = line.split()
        if len(p) < 9:
            continue
        xs = [float(v) * W for v in p[1::2]]
        ys = [float(v) * H for v in p[2::2]]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        count += 1

print(f"Drew {count} boxes")
cv2.imwrite(OUT_PATH, img)
print(f"Saved {OUT_PATH}")