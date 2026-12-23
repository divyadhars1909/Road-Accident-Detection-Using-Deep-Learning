from pathlib import Path
import random
import csv

ROOT = Path("data/raw")
OUTPUT = Path("data/processed")
random.seed(42)

groups = {
    "accident": ROOT / "Anomaly-Videos-Part-3" / "RoadAccidents",
    "normal": ROOT / "Normal_Videos_for_Event_Recognition",
}

# Split each class separately: 70% train, 15% validation, 15% test
rows = []

for label, folder in groups.items():
    videos = sorted(folder.glob("*.mp4"))
    random.shuffle(videos)

    n = len(videos)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)

    for i, video in enumerate(videos):
        if i < train_end:
            split = "train"
        elif i < val_end:
            split = "validation"
        else:
            split = "test"

        rows.append([video.name, str(video), label, split])

out_file = OUTPUT / "video_split.csv"
OUTPUT.mkdir(parents=True, exist_ok=True)

with out_file.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "path", "label", "split"])
    writer.writerows(rows)

print(f"Saved split file: {out_file}")
for split in ["train", "validation", "test"]:
    print(f"{split}: {sum(row[3] == split for row in rows)} videos")