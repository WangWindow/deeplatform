import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from core.experiment.scalers import save_scalers, scaler_values


def fitted(values):
    scaler = StandardScaler()
    scaler.fit(np.asarray(values, dtype=float).reshape(-1, 1))
    return scaler


class ScalerTests(unittest.TestCase):
    def test_saves_joblib_objects_and_a_numeric_copy(self):
        label, life_class = fitted([100, 200, 300]), fitted([1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as directory:
            save_scalers(directory, label, life_class)
            self.assertEqual(joblib.load(Path(directory) / 'label_scaler').mean_.tolist(), label.mean_.tolist())
            self.assertEqual(joblib.load(Path(directory) / 'life_class_scaler').scale_.tolist(), life_class.scale_.tolist())
            saved = json.loads((Path(directory) / 'scalers.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['label']['mean'], [200.0])
        self.assertEqual(saved['label']['scale'], label.scale_.tolist())
        self.assertEqual(saved['label']['var'], label.var_.tolist())
        self.assertEqual(saved['life_class']['mean'], [2.5])

    def test_log_eol_training_is_flagged(self):
        label = fitted([100, 200, 300])
        self.assertNotIn('log_eol', scaler_values(label))
        label.xq_log_eol_ = True
        self.assertIs(scaler_values(label)['log_eol'], True)


if __name__ == '__main__':
    unittest.main()
