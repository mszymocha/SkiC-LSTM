import numpy as np
import torch
from joblib import Parallel, delayed

from src.pipeline import prepare_full_data
from src.train import run_single_skier


def main():
    full_data, valid_skiers, n_classes, idx_to_label = prepare_full_data()

    n_gpus = torch.cuda.device_count()
    if n_gpus > 0:
        devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)]
    else:
        devices = [torch.device("cpu")]

    print(f"Using {len(devices)} devices: {devices}")

    results = Parallel(n_jobs=min(15, len(valid_skiers)))(
        delayed(run_single_skier)(skier, full_data, devices[(i % 5)%2], n_classes, idx_to_label)
        for i, skier in enumerate(valid_skiers)
    )

    print("LOSO Results:")
    for res in results:
        if res:
            print(res)

    avg_acc = np.mean([res[1]["test_acc"] for res in results if res])
    print(f"Average LOSO Test Accuracy: {avg_acc:.4f}")


if __name__ == "__main__":
    main()
