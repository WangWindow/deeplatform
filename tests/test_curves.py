import copy
import unittest
from unittest.mock import patch

import numpy as np

from components.datafactory import curves
from components.datafactory.BatteryLifeDataset import BatteryLifeDatasetFactory


def cycle(current):
    """构造一圈记录：电流为正表示充电，为负表示放电，其余信号随采样序号变化。"""
    current = np.asarray(current, dtype=float)
    count = len(current)
    return {
        'voltage_in_V': np.linspace(3.0, 4.2, count),
        'current_in_A': current,
        'charge_capacity_in_Ah': np.where(current > 0, np.linspace(0.0, 0.5, count), 0.5),
        'discharge_capacity_in_Ah': np.where(current < 0, np.linspace(0.0, 0.5, count), 0.5),
    }


def cell(*cycles):
    return {'nominal_capacity_in_Ah': 1.0, 'cycle_data': list(cycles)}


class CycleCurveTests(unittest.TestCase):
    def test_charge_first_cycle_keeps_all_charge_samples_and_filters_discharge(self):
        records = curves.cycle_records(cycle([0.5] * 10 + [-0.5] * 20))
        curve = curves.cycle_curve('MATR_b1c0.pkl', records, 1.0, 60)
        self.assertEqual(curve.shape, (3, 60))
        np.testing.assert_allclose(curve[1, :30], 0.5)
        # 充电终点的采样点保留在放电段的开头，这是与既有结果保持一致的行为
        self.assertEqual(curve[1, 30], 0.5)
        self.assertTrue((curve[1, 31:] < 0).all())

    def test_discharge_first_datasets_keep_all_discharge_samples_and_filter_charge(self):
        records = curves.cycle_records(cycle([-0.5] * 20 + [0.5] * 10))
        curve = curves.cycle_curve('RWTH_002.pkl', records, 1.0, 60)
        # 放电终点的采样点保留在充电段的开头，这是与既有结果保持一致的行为
        self.assertEqual(curve[1, 0], -0.5)
        self.assertTrue((curve[1, 2:30] > 0).all())
        np.testing.assert_allclose(curve[1, 30:], -0.5)

    def test_channels_are_normalised_by_peak_voltage_and_nominal_capacity(self):
        records = curves.cycle_records(cycle([2.0] * 10 + [-2.0] * 10))
        curve = curves.cycle_curve('MATR_b1c0.pkl', records, 2.0, 20)
        self.assertEqual(curve[0].max(), 1.0)
        self.assertEqual(curve[0].min(), 3.0 / 4.2)
        np.testing.assert_allclose(curve[1, :10], 1.0)
        self.assertTrue((curve[1, 11:] < 0).all())
        self.assertEqual(curve[2].min(), 0.0)
        self.assertTrue((curve[2] <= 0.25).all())

    def test_nominal_capacity_comes_from_the_file_except_for_two_datasets(self):
        cell_data = {'nominal_capacity_in_Ah': 5.0}
        self.assertEqual(curves.nominal_capacity('MATR_b1c0.pkl', cell_data), 5.0)
        self.assertEqual(curves.nominal_capacity('RWTH_002.pkl', cell_data), 1.85)
        self.assertEqual(curves.nominal_capacity('SNL_18650_NCA_25C_20-80_c0.pkl', cell_data), 3.2)

    def test_calb_datasets_are_told_apart_by_the_first_two_name_parts(self):
        # 同一圈先放电的记录：CALB_35 在名单里，放电段位于后半段；CALB_2024 不在
        discharge_first = curves.cycle_records(cycle([-0.5] * 20 + [0.5] * 10))
        self.assertLess(curves.cycle_curve('CALB_35_x.pkl', discharge_first, 1.0, 60)[1, 35], 0)
        self.assertGreater(curves.cycle_curve('CALB_2024_x.pkl', discharge_first, 1.0, 60)[1, 35], 0)


class CycleRecordTests(unittest.TestCase):
    def test_negative_capacity_rows_take_the_next_record_without_mutating_the_input(self):
        records = cycle([0.5] * 6)
        records['charge_capacity_in_Ah'][2] = -1.0
        original = copy.deepcopy(records)
        cleaned = curves.cycle_records(records)
        for key in curves.SIGNALS:
            self.assertEqual(cleaned[key][2], original[key][3])
        for key, values in original.items():
            np.testing.assert_array_equal(records[key], values)

    def test_trailing_negative_row_stays_nan_and_integer_signals_become_float(self):
        records = cycle([0.5] * 4)
        records['discharge_capacity_in_Ah'][-1] = -1.0
        records['current_in_A'] = [500, 500, 500, 500]
        cleaned = curves.cycle_records(records)
        self.assertTrue(np.isnan(cleaned['voltage_in_V'][-1]))
        self.assertEqual(cleaned['current_in_A'].dtype, np.float64)
        self.assertEqual(cleaned['current_in_A'][2], 500.0)

    def test_float32_signals_keep_their_precision(self):
        records = cycle([0.5] * 4)
        for key in curves.SIGNALS:
            records[key] = records[key].astype(np.float32)
        cleaned = curves.cycle_records(records)
        for key in curves.SIGNALS:
            self.assertEqual(cleaned[key].dtype, np.float32)


class ChargeDischargeCurvesTests(unittest.TestCase):
    def test_life_label_limits_how_many_cycles_are_read(self):
        curves_array = curves.charge_discharge_curves('MATR_b1c0.pkl', cell(*[cycle([0.5] * 4 + [-0.5] * 4)] * 3), 2, 3, 20)
        self.assertEqual(curves_array.shape, (3, 3, 20))
        self.assertTrue(curves_array[:2].any())
        self.assertFalse(curves_array[2].any())

    def test_missing_cycles_are_padded_with_zeros(self):
        curves_array = curves.charge_discharge_curves('MATR_b1c0.pkl', cell(cycle([0.5] * 4 + [-0.5] * 4)), 100, 3, 20)
        self.assertEqual(curves_array.shape, (3, 3, 20))
        self.assertTrue(curves_array[0].any())
        self.assertFalse(curves_array[1:].any())


class FactoryCurveTests(unittest.TestCase):
    def setUp(self):
        self.factory = BatteryLifeDatasetFactory.__new__(BatteryLifeDatasetFactory)
        self.factory.early_cycle_threshold, self.factory.charge_discharge_len = 3, 20
        self.factory.aug_helper = type('Augmentation', (), {'batch_aug': staticmethod(lambda values: (values, values))})()
        self.data = cell(*[cycle([0.5] * 4 + [-0.5] * 4)] * 4)
        self.read = patch.object(BatteryLifeDatasetFactory, 'read_cell_data_according_to_prefix')

    def test_read_cell_df_uses_the_shared_curve_functions(self):
        self.read.start().return_value = (self.data, 50)
        self.addCleanup(self.read.stop)
        result = self.factory.read_cell_df('MATR_b1c0.pkl')
        self.assertEqual(result[1], 50)
        self.assertEqual(result[2], 1.0)
        self.assertIs(result[3], result[0])
        np.testing.assert_array_equal(result[0], curves.charge_discharge_curves('MATR_b1c0.pkl', self.data, 50, 3, 20))

    def test_cell_without_life_label_is_skipped(self):
        self.read.start().return_value = (self.data, None)
        self.addCleanup(self.read.stop)
        self.assertIsNone(self.factory.read_cell_df('MATR_b1c0.pkl'))

    def test_samples_need_a_life_label_beyond_the_observation_window(self):
        self.read.start().return_value = (self.data, 3)
        self.addCleanup(self.read.stop)
        with patch('builtins.print'):
            self.assertEqual(self.factory.read_samples_from_one_cell('MATR_b1c0.pkl'), (None,) * 5)


if __name__ == '__main__':
    unittest.main()
