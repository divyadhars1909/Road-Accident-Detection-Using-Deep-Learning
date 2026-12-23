import numpy as np
import torch
from train_model import CNNLSTM, VideoDataset, DEVICE, MODEL_PATH

model = CNNLSTM().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)
model.eval()

for split in ["train", "validation", "test"]:
    dataset = VideoDataset(split)
    print(f"\n{split.upper()}")

    with torch.no_grad():
        for label_name, label_id in [("Normal", 0), ("Accident", 1)]:
            samples = [item for item in dataset.samples if item[1] == label_id]
            scores = []

            for path, _ in samples:
                frames = np.load(path).astype(np.float32) / 255.0
                x = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0)
                logits = model(x.to(DEVICE))
                prob = torch.softmax(logits, dim=1)[0, 1].item()
                scores.append(prob)

            if scores:
                print(
                    f"{label_name}: count={len(scores)}, "
                    f"mean accident probability={np.mean(scores):.4f}, "
                    f"min={np.min(scores):.4f}, max={np.max(scores):.4f}"
                )
                