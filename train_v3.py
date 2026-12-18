#!/usr/bin/env python3
"""Train the lightweight patch-to-swatch similarity network locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import cv2
import numpy as np
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from autogeoref.legend_audit import _features, _windows, reference_patches
from autogeoref.patch_matcher import LAYERS, WEIGHTS, PatchMatcher, descriptor, differences

ROOT = Path(__file__).resolve().parent
SEED = 173


def training_examples(profile_file, filename):
    """Pair only within a sheet. Validation points are never inputs."""
    profile = json.loads((ROOT / 'profiles' / profile_file).read_text())
    path = ROOT / 'data/maps' / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != profile['source']['image_sha256']:
        raise ValueError(f'اسکن {filename} با پروفایل آموزشی سازگار نیست.')
    rng = np.random.default_rng(SEED)
    with Image.open(path) as source:
        image = source.convert('RGB')
        entries = profile['entries']
        codes = [e['code_raw'] for e in entries]
        references, queries, targets = [], [], []
        for i, entry in enumerate(entries):
            grids = list(reference_patches(image, entry, 1., 24))
            signatures = [np.median(descriptor(_features(p)), axis=0) for p in grids]
            references.append(np.median(signatures, axis=0))
            grid = np.concatenate(grids)
            # Multiple prints of the same swatch: gain, tint, sensor noise,
            # blur and thin overlaid strokes. Never assign a new unit ID.
            n = 256
            samples = grid[rng.integers(len(grid), size=n)].astype(np.float32)
            samples *= rng.uniform(.91, 1.07, (n, 1, 1, 1))
            samples += rng.normal(0, 3, (n, 1, 1, 3))
            samples += rng.normal(0, 1.8, samples.shape)
            for k, patch in enumerate(samples):
                if k % 4 == 0:
                    cv2.line(patch, (0, int(rng.integers(9))), (8, int(rng.integers(9))), (52, 48, 47))
                if k % 3 == 0:
                    samples[k] = cv2.GaussianBlur(patch, (3, 3), .75)
            queries.extend(descriptor(_features(np.clip(samples, 0, 255))))
            targets.extend([i]*n)
        # Real near-caption patches supply weak labels for differences
        # between the printed guide and the actual fill on this scan.
        count = 0
        for item in profile.get('printed_codes', []):
            if item['code'] not in codes:
                continue
            idx = codes.index(item['code'])
            x, y, r, b = item['bbox']
            region = np.asarray(image.crop((x-8, y-8, r+8, b+8)).convert('RGB'))
            patches = _windows(region)[4:-4:5, 4:-4:5].reshape(-1, 9, 9, 3)
            values = descriptor(_features(patches))
            # Discard crossing contacts and dense caption ink.
            good = np.linalg.norm(values[:, :3]-references[idx][:3], axis=1) < 14
            values = values[good][:16]
            queries.extend(values)
            targets.extend([idx]*len(values))
            count += len(values)
    references = np.asarray(references)
    queries, targets = np.asarray(queries), np.asarray(targets)
    # Pair each positive with its two closest different colors, plus one
    # broader negative. The network learns similarity, not class numbers.
    dist = np.linalg.norm(queries[:, None, :3]-references[None, :, :3], axis=2)
    rows = np.arange(len(queries))
    dist[rows, targets] = np.inf
    order = dist.argsort(axis=1)
    negative = np.column_stack((order[:, :2], order[rows, rng.integers(2, len(entries)-1, len(queries))]))
    ids = np.column_stack((targets, negative))
    pairs = differences(queries[:, None, :], references[ids])
    return (pairs.reshape(-1, LAYERS[0]), (ids == targets[:, None]).ravel(),
            dict(source_sha256=digest, source=path.name, swatches=len(entries),
                 calibration_boxes=sum(len(e.get('calibration_boxes', [])) for e in entries),
                 augmented_patches=len(queries)-count, near_caption_patches=count))


def train(output):
    cv2.setNumThreads(1)
    sheets = [training_examples('shiraz.json', 'shiraz.jpg'),
              training_examples('v3/baghat.json', 'baghat.jpg')]
    x, y = (np.concatenate([s[i] for s in sheets]) for i in (0, 1))
    report = dict(sources=[s[2] for s in sheets])
    scaler = StandardScaler()
    features = scaler.fit_transform(x)
    model = MLPClassifier(hidden_layer_sizes=LAYERS[1:-1], activation='relu', batch_size=128,
                          random_state=SEED, max_iter=150, n_iter_no_change=8, tol=.0005)
    model.fit(features, y)
    weights = dict(mean=scaler.mean_, scale=scaler.scale_)
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        weights[f'w{i}'] = w
        weights[f'b{i}'] = b
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp)/'model.npz'
        np.savez_compressed(temp, **{k: v.astype(np.float32) for k, v in weights.items()})
        # Verify exported inference against the training library before publishing.
        from scipy.special import expit
        expected = model.predict_proba(features[::31])[:, 1]
        np.testing.assert_allclose(expit(PatchMatcher(temp).logits(x[::31])), expected, atol=1e-5)
        report.update(layers=LAYERS, pairs=len(x), seed=SEED, epochs=model.n_iter_,
                      parameters=sum(w.size for w in model.coefs_+model.intercepts_),
                      weights_sha256=hashlib.sha256(temp.read_bytes()).hexdigest())
        temp.replace(output)
    text = json.dumps(report, indent=2)
    output.with_suffix('.json').write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WEIGHTS)
    with threadpool_limits(limits=1):
        train(parser.parse_args().output)
