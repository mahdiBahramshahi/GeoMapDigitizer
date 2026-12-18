"""Small neural similarity model shared across sheets. No map IDs as inputs."""
from pathlib import Path

import numpy as np
from scipy.special import softmax

WEIGHTS = Path(__file__).resolve().parents[1] / 'data/models/legend_match_v1.npz'
LAYERS = (15, 24, 12, 1)


def descriptor(features):
    """Median Lab, interquartile spread, directional ink and paper highlights."""
    lo, mid, hi = np.split(features[:, :9], 3, axis=1)
    return np.column_stack((mid, hi-lo, features[:, 9:15], hi))


def differences(a, b):
    # Same scale for dark and light fills. Compress extreme ink outliers.
    return np.log1p(np.abs(a-b))


class PatchMatcher:
    def __init__(self, path=WEIGHTS):
        with np.load(path, allow_pickle=False) as data:
            shapes = {'mean': (LAYERS[0],), 'scale': (LAYERS[0],)}
            for i, (n, m) in enumerate(zip(LAYERS, LAYERS[1:])):
                shapes[f'w{i}'] = (n, m)
                shapes[f'b{i}'] = (m,)
            self.params = {key: data[key].astype(np.float32) for key in shapes}
        if (any(p.shape != shapes[k] or not np.isfinite(p).all() for k, p in self.params.items())
                or np.any(self.params['scale'] <= 0)):
            raise ValueError('وزن‌های مدل تطبیق راهنما معتبر نیستند.')

    def logits(self, pairs):
        p = self.params
        x = (pairs-p['mean'])/p['scale']
        for i in range(len(LAYERS)-1):
            x = x @ p[f'w{i}'] + p[f'b{i}']
            if i < len(LAYERS)-2:
                np.maximum(x, 0, out=x)
        return x[:, 0]

    def predict(self, patches, references):
        """Rank only the current legend, limiting peak pair memory."""
        output = np.empty((len(patches), len(references)), dtype=np.float32)
        step = max(1, 8192//len(references))
        for start in range(0, len(patches), step):
            delta = differences(patches[start:start+step, None, :], references[None, :, :])
            score = self.logits(delta.reshape(-1, LAYERS[0])).reshape(-1, len(references))
            output[start:start+step] = softmax(score, axis=1)
        return output
