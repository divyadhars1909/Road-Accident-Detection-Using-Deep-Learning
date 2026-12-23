from pathlib import Path
import cv2
import numpy as np

ROOT = Path("data/raw")
OUTPUT = Path("data/processed/pilot")
SIZE = (128, 128)
FRAMES_PER_VIDEO = 16

OUTPUT.mkdir(parents=True, exist_ok=True)

video_groups = {
    "accident": ROOT / "Anomaly-Videos-Part-3" / "RoadAccidents",
    "normal": ROOT / "Normal_Videos_for_Event_Recognition",
}

for label, folder in video_groups.items():
    videos = sorted(folder.rglob("*.mp4"))[:5]  # pilot: 5 videos per class
    print(f"{label}: processing {len(videos)} videos")

    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not cap.isOpened() or total < 1:
            print(f"Skipping unreadable video: {video_path.name}")
            cap.release()
            continue

        # Sample 16 frames evenly across the video
        indices = np.linspace(0, total - 1, FRAMES_PER_VIDEO, dtype=int)
        frames = []
        success = True

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                success = False
                break

            frame = cv2.resize(frame, SIZE)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        if not success or len(frames) != FRAMES_PER_VIDEO:
            print(f"Skipping incomplete sequence: {video_path.name}")
            continue

        array = np.stack(frames).astype(np.uint8)
        out_file = OUTPUT / f"{label}_{video_path.stem}.npy"
        np.save(out_file, array)
        print(f"Saved {out_file} | shape={array.shape}")

print("Pilot preprocessing finished.")