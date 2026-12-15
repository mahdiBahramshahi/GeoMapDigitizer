"""Explicit extension point for source-bound geological classifiers.

Add trusted local plugins in classifier_plugins.json as name: module:function.
See docs/WEB_GUIDE_FA.md for the callable contract.
"""
import importlib
import json
from pathlib import Path
import re

import numpy as np

BUILTINS = ('legend-learning', 'color', 'map-adaptive')
CONFIG = Path(__file__).resolve().parents[1] / 'classifier_plugins.json'


def plugins():
    if not CONFIG.exists():
        return {}
    data = json.loads(CONFIG.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('classifier_plugins.json must contain an object')
    for name, target in data.items():
        if not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]{0,63}', name) or name in BUILTINS:
            raise ValueError('Invalid or reserved classifier name')
        if not isinstance(target, str) or not re.fullmatch(r'[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*:[a-zA-Z_]\w*', target):
            raise ValueError('Classifier target must be module:function')
    return data


def classify(name, *, image, rgb, mask, entries, transform, ink_policy):
    target = plugins().get(name)
    if not target:
        raise ValueError('Unknown classifier')
    module, function = target.split(':')
    predictor = getattr(importlib.import_module(module), function)
    labels, cleaned, margin, report = predictor(image=image, rgb=rgb, mask=mask, entries=entries,
                                                transform=transform, ink_policy=ink_policy)
    labels, cleaned, margin = np.asarray(labels), np.asarray(cleaned), np.asarray(margin)
    if labels.shape != mask.shape or cleaned.shape != rgb.shape or margin.shape != mask.shape:
        raise ValueError('Classifier returned arrays with incorrect dimensions')
    if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels[mask], [e['unit_id'] for e in entries]).all():
        raise ValueError('Classifier returned invalid legend unit IDs')
    if not isinstance(report, dict) or cleaned.dtype != np.uint8:
        raise ValueError('Classifier must return a uint8 cleaned image and report dictionary')
    labels = labels.astype(np.int32, copy=True)
    labels[~mask] = 0
    return labels, cleaned, margin, report
