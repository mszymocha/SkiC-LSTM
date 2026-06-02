from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class SeqDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, sources: np.ndarray):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.sources = np.asarray(sources)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.y[index], self.sources[index]


def build_loader(
    x: np.ndarray,
    y: np.ndarray,
    src: np.ndarray,
    batch_size: int,
    shuffle: bool,
    *,
    pin_memory: bool = False,
    seed: int | None = None,
) -> Optional[DataLoader]:
    if y.size == 0:
        return None

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    dataset = SeqDataset(x, y, src)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )
