from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class ExmSegDataset(Dataset):
    def __init__(self, tile_dir, transform=None, cache=False):
        self.tile_paths = sorted(Path(tile_dir).glob("*.npy"))
        print(f"Discovered {len(self.tile_paths)} .npy tiles in '{tile_dir}'")
        self.transform = transform
        self.cache = cache
        self._data_cache = {} if cache else None

    def populate_cache(self):
        if not self.cache:
            raise RuntimeError("Dataset not initialised with cache=True")
        for path in tqdm(self.tile_paths, desc="Populating cache"):
            p = str(path)
            if p not in self._data_cache:
                raw = np.load(p, allow_pickle=True).item()
                self._data_cache[p] = {
                    "image": raw["image"].astype(np.float32),   # (D,H,W) already [0,1]
                    "label": raw["label"].astype(np.int64),     # (D,H,W)
                }

    def __getitem__(self, idx):
        path = str(self.tile_paths[idx])
        if self.cache and path in self._data_cache:
            data = self._data_cache[path]
        else:
            raw = np.load(path, allow_pickle=True).item()
            data = {
                "image": raw["image"].astype(np.float32),
                "label": raw["label"].astype(np.int64),
            }
            if self.cache:
                self._data_cache[path] = data

        # MONAI dict transforms expect a channel dim on both image and label
        sample = {
            "image": data["image"][np.newaxis],   # (1,D,H,W)
            "label": data["label"][np.newaxis],   # (1,D,H,W)
        }

        if self.transform:
            sample = self.transform(sample)

        image = sample["image"]
        label = sample["label"]

        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.asarray(image))
        if not isinstance(label, torch.Tensor):
            label = torch.from_numpy(np.asarray(label))

        # Return image (1,D,H,W) float32, label (D,H,W) int64
        return {"image": image.float(), "label": label.squeeze(0).long()}

    def __len__(self):
        return len(self.tile_paths)

    def __str__(self):
        cached = len(self._data_cache) if self._data_cache else 0
        return (
            f"{cached} tiles cached / {len(self.tile_paths)} total"
            if self.cache
            else f"Cache disabled — {len(self.tile_paths)} tiles"
        )
