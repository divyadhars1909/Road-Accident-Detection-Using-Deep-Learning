from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score
)

from predict_video import CNNLSTM

DATA_DIR = Path("data/processed/sequences/test")
MODEL_PATH = Path("outputs/cnn_lstm_best.pth")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CLASS_NAMES = ["Normal", "Accident"]
THRESHOLD = 0.55


def main():
    model = CNNLSTM().to(DEVICE)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    y_true = []
    y_pred = []

    for class_name, label in [("normal", 0), ("accident", 1)]:
        folder = DATA_DIR / class_name

        for path in sorted(folder.glob("*.npy")):
            sequence = np.load(path).astype(np.float32) / 255.0
            tensor = torch.from_numpy(sequence).permute(0, 3, 1, 2)
            tensor = tensor.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                probabilities = torch.softmax(model(tensor), dim=1)[0]

            accident_probability = probabilities[1].item()
            prediction = 1 if accident_probability >= THRESHOLD else 0

            y_true.append(label)
            y_pred.append(prediction)

            print(
                f"{path.name}: actual={CLASS_NAMES[label]}, "
                f"predicted={CLASS_NAMES[prediction]}, "
                f"accident probability={accident_probability:.3f}"
            )

    print(f"\nTest results at threshold {THRESHOLD:.2f}:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.3f}")


if __name__ == "__main__":
    main()