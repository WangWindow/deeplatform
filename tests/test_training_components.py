import unittest

import torch
import yaml

from components.loss.mse import Mse
from components.others.earlystop import EarlyStop


class TrainingComponentTests(unittest.TestCase):
    def test_sample_weights_apply_to_each_sample_and_gradients(self):
        predictions = torch.tensor([[1.0], [3.0]], requires_grad=True)
        per_sample_loss = Mse()(predictions, torch.zeros_like(predictions))
        weights = torch.tensor([[1.0], [2.0]])
        loss = torch.mean(per_sample_loss * weights)
        self.assertEqual(loss.item(), 9.5)
        loss.backward()
        torch.testing.assert_close(predictions.grad, torch.tensor([[1.0], [6.0]]))

    def test_early_stop_direction_from_yaml(self):
        direction = yaml.safe_load('direction: less')['direction']
        early_stop = EarlyStop(True, 2, 0, 'mape', direction, verbose=False)
        early_stop.check({'mape': 0.3}, 1)
        self.assertTrue(early_stop.is_best)
        early_stop.check({'mape': 0.4}, 2)
        early_stop.check({'mape': 0.5}, 3)
        self.assertTrue(early_stop.should_stop)

    def test_early_stop_skips_epochs_without_a_validation_value(self):
        for direction, value in [('less', 0.3), ('higher', 0.7)]:
            with self.subTest(direction=direction):
                early_stop = EarlyStop(True, 1, 0, 'mape', direction, verbose=False)
                early_stop.check({'mape': value}, 1)
                for epoch in (2, 3):
                    self.assertFalse(early_stop.check({'mape': None}, epoch))
                    self.assertFalse(early_stop.is_best)
                self.assertEqual(early_stop.counter, 0)


if __name__ == '__main__':
    unittest.main()
