import csv
import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None


class TestDatasetSplitManifest(unittest.TestCase):
    """Verify integrity of the tracked UCF-Crime stratified split manifest."""

    def test_video_split_csv_structure_and_counts(self):
        csv_path = REPO_ROOT / "data" / "processed" / "video_split.csv"
        self.assertTrue(csv_path.exists(), "video_split.csv must exist")

        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 200)
        splits = {row["split"] for row in rows}
        self.assertEqual(splits, {"train", "validation", "test"})


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestCNNLSTMModel(unittest.TestCase):
    """Verify CNN-LSTM architecture shapes, parameter count, and checkpoint."""

    def _get_model_cls(self):
        if HAS_CV2:
            from src.predict_video import CNNLSTM
            return CNNLSTM
        from src.train_model import CNNLSTM
        return CNNLSTM

    def test_forward_shape_and_parameter_count(self):
        import torch

        CNNLSTM = self._get_model_cls()
        model = CNNLSTM()
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(param_count, 30306)

        dummy_clip = torch.zeros((2, 16, 3, 128, 128), dtype=torch.float32)
        with torch.no_grad():
            logits = model(dummy_clip)
        self.assertEqual(tuple(logits.shape), (2, 2))

    def test_pretrained_checkpoint_loads_and_outputs_valid_probabilities(self):
        import torch

        checkpoint_path = REPO_ROOT / "outputs" / "cnn_lstm_best.pth"
        self.assertTrue(checkpoint_path.exists(), "Pretrained checkpoint must exist")

        CNNLSTM = self._get_model_cls()
        model = CNNLSTM()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()

        sample = torch.zeros((1, 16, 3, 128, 128), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(model(sample), dim=1)[0]

        self.assertAlmostEqual(float(probs.sum().item()), 1.0, places=5)
        self.assertTrue(0.0 <= float(probs[1].item()) <= 1.0)


if __name__ == "__main__":
    unittest.main()
