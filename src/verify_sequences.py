from pathlib import Path
import numpy as np

ROOT = Path("data/processed/sequences")

expected_shape = (16, 128, 128, 3)

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()}")
    total = 0

    for label in ["accident", "normal"]:
        files = sorted((ROOT / split / label).glob("*.npy"))
        total += len(files)

        print(f"  {label}: {len(files)} sequences")

        if files:
            sample = np.load(files[0])
            print(f"    sample shape: {sample.shape}")
            if sample.shape != expected_shape:
                print(f"    WARNING: unexpected shape in {files[0].name}")

    print(f"  Total: {total}")

print("\nVerification complete.")