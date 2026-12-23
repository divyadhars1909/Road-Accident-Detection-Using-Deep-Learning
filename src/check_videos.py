from pathlib import Path
import cv2

folders = {
    "Accident": Path("data/raw/Anomaly-Videos-Part-3"),
    "Normal": Path("data/raw/Normal_Videos_for_Event_Recognition"),
}

for label, folder in folders.items():
    videos = sorted(folder.rglob("*.mp4"))
    print(f"\n{label}: found {len(videos)} MP4 videos")

    if not videos:
        print(f"No MP4 files found under: {folder}")
        continue

    video_path = videos[0]
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path)
        continue

    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print("Sample:", video_path)
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps:.2f} | Frames: {total_frames}")
    print("First frame decoded:", ok)