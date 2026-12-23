from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix


# Paths are relative to the project root
DATA_DIR = Path("data/processed/sequences")
OUTPUT_DIR = Path("outputs")
MODEL_PATH = OUTPUT_DIR / "cnn_lstm_best.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

BATCH_SIZE = 4
EPOCHS = 15
LEARNING_RATE = 0.001

# Fixed label mapping used by training, evaluation, and prediction
CLASS_TO_LABEL = {
    "normal": 0,
    "accident": 1
}
CLASS_NAMES = ["Normal", "Accident"]


class VideoDataset(Dataset):
    def __init__(self, split):
        self.samples = []

        split_dir = DATA_DIR / split

        for class_name, label in CLASS_TO_LABEL.items():
            class_dir = split_dir / class_name

            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Missing folder: {class_dir}\n"
                    "Check that preprocessing has finished."
                )

            for file_path in sorted(class_dir.glob("*.npy")):
                self.samples.append((file_path, label))

        if not self.samples:
            raise RuntimeError(
                f"No .npy sequences found in {split_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        file_path, label = self.samples[index]

        sequence = np.load(file_path).astype(np.float32) / 255.0

        # Input array: frames, height, width, channels
        # PyTorch format: frames, channels, height, width
        sequence = torch.from_numpy(sequence).permute(0, 3, 1, 2)

        return sequence, torch.tensor(label, dtype=torch.long)


class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        batch_size, frames, channels, height, width = x.shape

        x = x.reshape(
            batch_size * frames,
            channels,
            height,
            width
        )

        x = self.cnn(x)
        x = x.reshape(batch_size, frames, 32)

        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_items = 0

    for sequences, labels in loader:
        sequences = sequences.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(sequences)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        predictions = torch.argmax(outputs, dim=1)

        total_loss += loss.item() * labels.size(0)
        total_correct += (predictions == labels).sum().item()
        total_items += labels.size(0)

    average_loss = total_loss / total_items
    accuracy = total_correct / total_items

    return average_loss, accuracy


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = VideoDataset("train")
    validation_dataset = VideoDataset("validation")
    test_dataset = VideoDataset("test")

    train_labels = [label for _, label in train_dataset.samples]
    class_counts = np.bincount(train_labels, minlength=2)

    print("Class mapping:", CLASS_TO_LABEL)
    print("Training class counts (Normal, Accident):", class_counts)
    print("Training on:", DEVICE)

    # Give each class equal total sampling weight.
    sample_weights = [
        1.0 / class_counts[label]
        for label in train_labels
    ]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = CNNLSTM().to(DEVICE)

    # The sampler balances classes, so use ordinary cross-entropy loss.
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        validation_loss, validation_accuracy = run_epoch(
            model,
            validation_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train loss {train_loss:.4f}, "
            f"acc {train_accuracy:.3f} | "
            f"val loss {validation_loss:.4f}, "
            f"acc {validation_accuracy:.3f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print("Saved best validation checkpoint.")

    # Load the best validation checkpoint for final test evaluation.
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(DEVICE)
            outputs = model(sequences)
            predictions = torch.argmax(outputs, dim=1).cpu().tolist()

            y_true.extend(labels.tolist())
            y_pred.extend(predictions)

    print("\nTest results:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print(f"\nSaved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()