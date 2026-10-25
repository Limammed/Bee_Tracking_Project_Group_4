import os
import cv2

# ---------- SETTINGS ----------
VIDEO_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\Videos\M01C02_final.mp4"
OUT_PATH   = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\cropped_video\cropped_video.mp4"
START_SECONDS = 15 * 60 + 15   # 15:15
END_SECONDS   = 15 * 60 + 46   # 15:46
# ------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit(f"Could not open video: {VIDEO_PATH}")

FPS = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
start_frame = round(START_SECONDS * FPS)
end_frame = round(END_SECONDS * FPS)
print(f"Video FPS: {FPS}")
print(f"Crop frames {start_frame} to {end_frame} ({(end_frame - start_frame) / FPS:.1f} s)")

cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
landed = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
if landed != start_frame:
    print(f"Seek landed on {landed}, reading forward to {start_frame}...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for _ in range(start_frame):
        cap.grab()

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
writer = cv2.VideoWriter(OUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

written = 0
while start_frame + written < end_frame:
    ok, frame = cap.read()
    if not ok:
        break
    writer.write(frame)
    written += 1

writer.release()
cap.release()
print(f"Wrote {written} frames ({written / FPS:.1f} s) to {OUT_PATH}")