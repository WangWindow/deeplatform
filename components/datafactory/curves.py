"""把一块电池的逐圈记录重采样为固定长度的充放电曲线。

只依赖 numpy，不读取文件，也不依赖数据工厂的目录结构，平台的数据工厂
和外部工具共用这一份实现。charge_discharge_curves() 返回
[圈数, 3, 每圈采样点]：三个通道依次是归一化电压、倍率和归一化容量，
每圈前半段充电、后半段放电，缺少的循环补零。
"""

import numpy as np

# 构造曲线所需的四路信号
SIGNALS = ('voltage_in_V', 'current_in_A', 'charge_capacity_in_Ah', 'discharge_capacity_in_Ah')
# 这些数据集的每个循环先放电再充电
DISCHARGE_FIRST = ('RWTH', 'OX', 'ZN-coin', 'CALB_0', 'CALB_35', 'CALB_45')
CURRENT_THRESHOLD = 0.01


def nominal_capacity(file_name, cell):
    """返回额定容量（Ah）。RWTH 和 SNL 的 18650 NCA 电芯不使用文件内的值。"""
    if file_name.startswith('RWTH'):
        return 1.85
    if file_name.startswith('SNL_18650_NCA_25C_20-80'):
        return 3.2
    return cell['nominal_capacity_in_Ah']


def _backfill(values):
    """每个 NaN 取同一列中其后第一条有效记录，其后没有有效记录时保持 NaN。"""
    missing = np.flatnonzero(np.isnan(values))
    if not len(missing):
        return values
    valid = np.flatnonzero(~np.isnan(values))
    # 每个缺失位置之后的第一条有效记录
    following = np.searchsorted(valid, missing, side='right')
    reachable = following < len(valid)
    filled = values.copy()
    filled[missing[reachable]] = values[valid[following[reachable]]]
    return filled


def cycle_records(sub_cycle_data):
    """返回一圈内各信号的数组，不修改传入的记录。

    容量为负的整行先置为 NaN，再按列回填；末尾没有后续有效记录的行保持
    NaN，随后被电流阈值过滤掉。整数信号按浮点处理。
    """
    records = {}
    for key in SIGNALS:
        values = np.array(sub_cycle_data[key], copy=True)
        if not np.issubdtype(values.dtype, np.floating):
            values = values.astype(np.float64)
        records[key] = values
    charge = records['charge_capacity_in_Ah']
    discharge = records['discharge_capacity_in_Ah']
    negative = (charge < 0) | (discharge < 0)
    if negative.any():
        for values in records.values():
            values[negative] = np.nan
    return {key: _backfill(values) for key, values in records.items()}


def resample(voltages, currents, capacities, points):
    """把一段按采集顺序排列的记录线性插值到 points // 2 个点。"""
    count = points // 2
    raw_bases = np.arange(1, len(voltages) + 1)
    interp_bases = np.linspace(1, len(voltages) + 1, num=count, endpoint=True)
    return (
        np.interp(interp_bases, raw_bases, voltages),
        np.interp(interp_bases, raw_bases, currents),
        np.interp(interp_bases, raw_bases, capacities),
    )


def cycle_curve(file_name, records, nominal, points):
    """把一圈记录重采样为 [3, points]：前半段充电，后半段放电。

    充电终点是最后一个电流不低于 0.01C 的位置，放电终点是最后一个不高于
    -0.01C 的位置。先充电的循环取充电终点之前的全部记录作为充电段，再从
    充电终点起筛选出电流绝对值大于 0.01C 的记录作为放电段；先放电的循环
    相反，放电段保留全部记录，充电段经过筛选。
    """
    voltage = records['voltage_in_V']
    current = records['current_in_A']
    charge_capacity = records['charge_capacity_in_Ah']
    discharge_capacity = records['discharge_capacity_in_Ah']
    current_in_c = current / nominal
    charge_end = np.nonzero(current_in_c >= CURRENT_THRESHOLD)[0][-1]
    discharge_end = np.nonzero(current_in_c <= -CURRENT_THRESHOLD)[0][-1]
    prefix = file_name.split('_')[0]
    if prefix == 'CALB':
        prefix = '_'.join(file_name.split('_')[:2])
    if prefix in DISCHARGE_FIRST:
        discharge_slice, charge_slice = slice(0, discharge_end), slice(discharge_end, None)
        # 充电段去掉静置和其他相的记录，放电段保留全部记录
        keep = np.abs(current[charge_slice] / nominal) > CURRENT_THRESHOLD
        charge = tuple(signal[charge_slice][keep] for signal in (voltage, current, charge_capacity))
        discharge = (voltage[discharge_slice], current[discharge_slice], discharge_capacity[discharge_slice])
    else:
        # 放电段去掉静置和其他相的记录，充电段保留全部记录
        discharge_slice, charge_slice = slice(charge_end, None), slice(0, charge_end)
        keep = np.abs(current[discharge_slice] / nominal) > CURRENT_THRESHOLD
        discharge = tuple(signal[discharge_slice][keep] for signal in (voltage, current, discharge_capacity))
        charge = (voltage[charge_slice], current[charge_slice], charge_capacity[charge_slice])
    charge_voltage, charge_current, charge_capacity = resample(*charge, points)
    discharge_voltage, discharge_current, discharge_capacity = resample(*discharge, points)
    voltage_curve = np.concatenate([charge_voltage, discharge_voltage])
    current_curve = np.concatenate([charge_current, discharge_current])
    capacity_curve = np.concatenate([charge_capacity, discharge_capacity])
    return np.concatenate(
        [
            voltage_curve.reshape(1, points) / max(voltage_curve),
            current_curve.reshape(1, points) / nominal,
            capacity_curve.reshape(1, points) / nominal,
        ],
        axis=0,
    )


def charge_discharge_curves(file_name, cell, eol, cycles, points):
    """返回一块电池前 cycles 圈的曲线 [cycles, 3, points]。

    只读取不超过寿命终点 eol 的循环，没有记录的循环补零。file_name 决定
    额定容量的取值和充放电的先后顺序。
    """
    nominal = nominal_capacity(file_name, cell)
    available = min(cycles, eol, len(cell['cycle_data']))
    curves = np.zeros((cycles, 3, points))
    for index in range(available):
        records = cycle_records(cell['cycle_data'][index])
        curves[index] = cycle_curve(file_name, records, nominal, points)
    return curves
