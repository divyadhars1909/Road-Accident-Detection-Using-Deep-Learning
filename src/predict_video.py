from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn


# Project settings
DATA_SIZE = 128
NUM_FRAMES = 16

MODEL_PATH = Path("outputs/cnn_lstm_best.pth")

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Use the validation-selected threshold used in evaluation
ACCIDENT_THRESHOLD = 0.55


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


def extract_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Could not read the video's frame count.")

    # Select 16 evenly spaced frames from the video
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES,
        dtype=int
    )

    frames = []

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if not success:
            cap.release()
            raise RuntimeError(
                f"Could not read frame {frame_index} from the video."
            )

        frame = cv2.resize(frame, (DATA_SIZE, DATA_SIZE))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    # Convert to the same input format used during training
    array = np.array(frames, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2)

    # Add batch dimension: (1, frames, channels, height, width)
    return tensor.unsqueeze(0)


def main():
    if len(sys.argv) != 2:
        print(
            'Usage: python src/predict_video.py "path/to/video.mp4"'
        )
        return

    video_path = Path(sys.argv[1])

    if not video_path.is_file():
        print(f"Video file not found: {video_path}")
        return

    if not MODEL_PATH.is_file():
        print(f"Model file not found: {MODEL_PATH}")
        print("Train the model first using: python src/train_model.py")
        return

    # Load the saved trained model
    model = CNNLSTM().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    # Process the input video and predict
    video_tensor = extract_frames(video_path).to(DEVICE)

    with torch.no_grad():
        logits = model(video_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    normal_probability = probabilities[0].item()
    accident_probability = probabilities[1].item()

    # Apply the same 0.55 threshold used for test evaluation
    if accident_probability >= ACCIDENT_THRESHOLD:
        prediction = "Accident"
    else:
        prediction = "Normal"

    print("\nVideo:", video_path.name)
    print("Prediction:", prediction)
    print(f"Normal probability: {normal_probability:.2%}")
    print(f"Accident probability: {accident_probability:.2%}")
    print(f"Decision threshold: {ACCIDENT_THRESHOLD:.2f}")
    print("\nNote: Experimental clip-level prediction, not real-time detection.")


if __name__ == "__main__":
    main()