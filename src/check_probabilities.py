from pathlib import Path
import numpy as np
import torch

from predict_video import CNNLSTM

DATA_DIR = Path("data/processed/sequences/test")
MODEL_PATH = Path("outputs/cnn_lstm_best.pth")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = CNNLSTM().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)
model.eval()

print("Class | Accident probability")

for class_name in ["normal", "accident"]:
    folder = DATA_DIR / class_name

    for file_path in sorted(folder.glob("*.npy")):
        sequence = np.load(file_path).astype(np.float32) / 255.0
        tensor = torch.from_numpy(sequence).permute(0, 3, 1, 2).unsqueeze(0)
        tensor = tensor.to(DEVICE)

        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1)[0]

        accident_probability = probabilities[1].item()
        print(f"{class_name:8} | {file_path.name:35} | {accident_probability:.3f}")