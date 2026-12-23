from pathlib import Path
import csv
import cv2
import numpy as np

CSV_FILE = Path("data/processed/video_split.csv")
OUTPUT = Path("data/processed/sequences")
SIZE = (128, 128)
FRAMES_PER_VIDEO = 16

OUTPUT.mkdir(parents=True, exist_ok=True)

with CSV_FILE.open(newline="") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    video_path = Path(row["path"])
    label = row["label"]
    split = row["split"]

    out_dir = OUTPUT / split / label
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"{video_path.stem}.npy"
    if out_file.exists():
        continue

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not cap.isOpened() or total < 1:
        print(f"Skipping unreadable video: {video_path.name}")
        cap.release()
        continue

    indices = np.linspace(0, total - 1, FRAMES_PER_VIDEO, dtype=int)
    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            frames = []
            break

        frame = cv2.resize(frame, SIZE)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) != FRAMES_PER_VIDEO:
        print(f"Skipping incomplete sequence: {video_path.name}")
        continue

    np.save(out_file, np.stack(frames).astype(np.uint8))
    print(f"Saved: {split}/{label}/{out_file.name}")

print("Preprocessing finished.")