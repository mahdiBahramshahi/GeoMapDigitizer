import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from autogeoref import classifier_registry as registry


class ClassifierRegistryTests(unittest.TestCase):
    def test_registered_plugin_runs_and_rejects_unknown_units(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / 'plugins.json'
            config.write_text(json.dumps({'custom': 'test_classifier_plugin:predict'}))
            module = types.ModuleType('test_classifier_plugin')
            def predict(**kwargs):
                return np.full((2, 2), 7), kwargs['rgb'], np.ones((2, 2)), {'method': 'test'}
            module.predict = predict
            with patch.object(registry, 'CONFIG', config), patch.dict(sys.modules, {'test_classifier_plugin': module}):
                args = dict(image=None, rgb=np.zeros((2, 2, 3), np.uint8), mask=np.array([[1, 1], [1, 0]], bool),
                            entries=[{'unit_id': 7}], transform=None, ink_policy='conservative')
                labels, _, _, _ = registry.classify('custom', **args)
                self.assertEqual(labels.tolist(), [[7, 7], [7, 0]])
                args['entries'] = [{'unit_id': 8}]
                with self.assertRaisesRegex(ValueError, 'invalid legend'):
                    registry.classify('custom', **args)
