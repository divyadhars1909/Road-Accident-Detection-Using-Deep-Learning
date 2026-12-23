from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score

from predict_video import CNNLSTM

DATA_DIR = Path("data/processed/sequences/validation")
MODEL_PATH = Path("outputs/cnn_lstm_best.pth")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = CNNLSTM().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)
model.eval()

actual = []
accident_scores = []

for class_name, label in [("normal", 0), ("accident", 1)]:
    for path in sorted((DATA_DIR / class_name).glob("*.npy")):
        sequence = np.load(path).astype(np.float32) / 255.0
        tensor = torch.from_numpy(sequence).permute(0, 3, 1, 2).unsqueeze(0)
        tensor = tensor.to(DEVICE)

        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]

        actual.append(label)
        accident_scores.append(probs[1].item())

actual = np.array(actual)
scores = np.array(accident_scores)

print("Validation videos:", len(actual))
print("Threshold | Accuracy | Balanced accuracy")

best_threshold = 0.5
best_score = -1

for threshold in np.arange(0.30, 0.81, 0.05):
    predicted = (scores >= threshold).astype(int)
    acc = accuracy_score(actual, predicted)
    bal_acc = balanced_accuracy_score(actual, predicted)

    print(f"{threshold:.2f}      | {acc:.3f}    | {bal_acc:.3f}")

    if bal_acc > best_score:
        best_score = bal_acc
        best_threshold = threshold

print(f"\nSelected validation threshold: {best_threshold:.2f}")
print("Validation confusion matrix:")
print(confusion_matrix(actual, (scores >= best_threshold).astype(int)))