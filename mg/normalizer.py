"""z-score normalization for the condition vector.

Lifted from MolGene_v1/ours/properties.py, with the RDKit property
computation dropped: neither conditioning property here is an RDKit
descriptor. `range` (max - min over the pool) is kept because it is what
NMAE and NRMSE are divided by, and HOF and density differ by four orders of
magnitude -- an unnormalized mean error over the two would be the HOF error
with rounding noise attached.
"""
import json

import numpy as np

CONDITION_NAMES = ["hof", "density"]
COND_DIM = len(CONDITION_NAMES)


class PropertyNormalizer:
    def __init__(self, mean=None, std=None, prange=None):
        self.mean = mean
        self.std = std
        self.range = prange

    def fit(self, props):
        props = np.asarray(props, dtype=np.float64)
        self.mean = props.mean(axis=0)
        self.std = props.std(axis=0)
        self.std = np.where(self.std < 1e-6, 1e-6, self.std)
        self.range = props.max(axis=0) - props.min(axis=0)
        self.range = np.where(self.range < 1e-6, 1e-6, self.range)
        return self

    def transform(self, props):
        return (np.asarray(props, dtype=np.float64) - self.mean) / self.std

    def inverse_transform(self, z):
        return np.asarray(z, dtype=np.float64) * self.std + self.mean

    def to_dict(self):
        return {"mean": np.asarray(self.mean).tolist(),
                "std": np.asarray(self.std).tolist(),
                "range": np.asarray(self.range).tolist()}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["mean"]), np.array(d["std"]), np.array(d["range"]))

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
