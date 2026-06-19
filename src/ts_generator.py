import sys
import numpy as np
import random
from tqdm import tqdm
import re
import json
from typing import *
from trend_utils import generate_random_points, generate_trend_prompt, generate_trend_curve, generate_trend_list, generate_arima_series
import copy
import pywt
from scipy.interpolate import interp1d
from config import ALL_ATTRIBUTE_SET

# Config
ENABLE_MULTIPLE_TREND = True
ENABLE_DROP_PROMPT = True
ENABLE_MULTIPLE_SEASONAL = False
ENABLE_MULTIPLE_NOISE = False

BACKGROUND_PERIODIC_SPIKE_PROB = 0.02
BACKGROUND_SPIKE_MIN_PERIOD = 16
BACKGROUND_SPIKE_WIDTH_RATIO_MIN = 0.10
BACKGROUND_SPIKE_WIDTH_RATIO_MAX = 0.20
BACKGROUND_SPIKE_WIDTH_MIN = 2
BACKGROUND_SPIKE_WIDTH_MAX = 20
BACKGROUND_SPIKE_WIDTH_PERIOD_CAP = 0.35
BACKGROUND_SPIKE_BASE_AMP_MIN = 5.0
BACKGROUND_SPIKE_BASE_AMP_MAX = 10.0
BACKGROUND_SPIKE_JITTER_RATIO = 0.5
BACKGROUND_PERIODIC_NOISE_MODULATION_PROB = 0.10
BACKGROUND_NOISE_MULTIPLIER_MEAN = 5.0
BACKGROUND_NOISE_MULTIPLIER_STD = 2.0
BACKGROUND_NOISE_MULTIPLIER_MIN = 0.0
BACKGROUND_NOISE_MULTIPLIER_MAX = 10.0
BACKGROUND_NOISE_SEGMENT_RATIO_MIN = 0.20
BACKGROUND_NOISE_SEGMENT_RATIO_MAX = 0.80

all_wavelet_families = ['db2', 'db4', 'sym2', 'sym5', 'coif1', 'coif3', 'haar', 'bior1.3', 'dmey']
all_attribute_set = ALL_ATTRIBUTE_SET


def generate_random_attributes(overall_attribute: Dict[str, Dict[str, float]], change_attribute: Dict[str, float], change_positions: Optional[List[Tuple[Optional[int], Optional[float]]]] = None, seq_len: int = 512):
    if change_positions is None:
        change_positions = [(None, None) for _ in range(random.randint(0, 5))]
    description = {}

    description["seasonal"] = {
        "type": np.random.choice(list(overall_attribute['seasonal']), p=np.array(list(overall_attribute['seasonal'].values()))/sum(list(overall_attribute['seasonal'].values())))
    }

    trend_candidates = overall_attribute['trend'].copy()
    if not ENABLE_MULTIPLE_TREND and "multiple" in trend_candidates:
        trend_candidates.pop("multiple")
    trend_char = np.random.choice(list(trend_candidates), p=np.array(list(trend_candidates.values()))/sum(list(trend_candidates.values())))
    
    description["trend"] = {
        "type": trend_char
    }

    num_local_chars = len(change_positions)
    local_chars = list(np.random.choice(list(change_attribute), size=num_local_chars, p=np.array(list(change_attribute.values()))/sum(list(change_attribute.values()))))
    
    description["local"] = []
    for char in local_chars:
        local_position, local_amplitude = change_positions.pop()
        description["local"].append({
            "type": char,
            "position_start": local_position,
            "amplitude": local_amplitude
        })

    if 'no periodic fluctuation' not in description["seasonal"]['type']:
        description["frequency"] = {'type': np.random.choice(list(overall_attribute['frequency']), p=np.array(list(overall_attribute['frequency'].values()))/sum(list(overall_attribute['frequency'].values())))}
    else:
        description["frequency"] = {'type': 'no periodicity'}
        
    description["noise"] = {'type': np.random.choice(list(overall_attribute['noise']), p=np.array(list(overall_attribute['noise'].values()))/sum(list(overall_attribute['noise'].values())))}

    return description

def generate_controlled_attributes(attribute_set, change_positions: Optional[List[Tuple[Optional[int], Optional[float]]]] = None, num_seasonal_anomalies: Optional[int] = None):
    """
    从 attribute_set 生成受控属性。
    
    Parameters:
    ----------
    attribute_set : dict
        属性集合，通常来自 synthetic.json 中的 metric 配置
    change_positions : list of tuple, optional
        局部变化的位置和振幅列表
    num_seasonal_anomalies : int, optional
        季节性异常的数量。如果为 None，会根据情况自动确定
    
    Returns:
    -------
    dict
        生成的属性字典，包含 num_seasonal_anomalies 字段
    """
    if change_positions is None:
        change_positions = [(None, None) for _ in range(random.randint(0, 5))]
    description = {}

    seasonal_p = [all_attribute_set['overall_attribute']['seasonal'][i] for i in attribute_set['seasonal']['attributes']]
    description["seasonal"] = {
        "type": np.random.choice(list(attribute_set['seasonal']['attributes']), p=np.array(seasonal_p)/sum(seasonal_p)),
        "amplitude": random.uniform(attribute_set['seasonal']['amplitude']['min'], attribute_set['seasonal']['amplitude']['max'])
    }
    
    if not ENABLE_MULTIPLE_TREND:
        if "multiple" in attribute_set['trend']['attributes']:
            attribute_set['trend']['attributes'].remove("multiple")
            if len(attribute_set['trend']['attributes']) == 0:
                attribute_set['trend']['attributes'] = ['increase', 'decrease', 'keep steady']
    trend_p = [all_attribute_set['overall_attribute']['trend'][i] for i in attribute_set['trend']['attributes']]
    description["trend"] = {
        "type": np.random.choice(list(attribute_set['trend']['attributes']), p=np.array(trend_p)/sum(trend_p)),
        "start": random.uniform(attribute_set['trend']['start']['min'], attribute_set['trend']['start']['max']),
        "amplitude": random.uniform(attribute_set['trend']['amplitude']['min'], attribute_set['trend']['amplitude']['max'])
    }
    if description["trend"]["type"] == "arima":
        description["seasonal"]['type'] = 'no periodic fluctuation'
        description["seasonal"]['amplitude'] = 0.0

    num_local_chars = len(change_positions)
    change_p = [all_attribute_set['change'][i] for i in attribute_set['change']['attributes']]
    local_chars = list(np.random.choice(list(attribute_set['change']['attributes']), size=num_local_chars, p=np.array(change_p)/sum(change_p)))
    
    description["local"] = []
    for char in local_chars:
        description["local"].append({
            "type": char,
            "position_start": None,
            "amplitude": random.uniform(attribute_set['change']['amplitude']['min'], attribute_set['change']['amplitude']['max'])
        })

    if 'no periodic fluctuation' not in description["seasonal"]['type']:
        # Generate period and then determine type
        period = random.uniform(attribute_set['seasonal']['period']['min'], attribute_set['seasonal']['period']['max'])
        if period < 30.0:
            description["frequency"] = {'type': 'high frequency', 'period': round(period, 1)}
        else:
            description["frequency"] = {'type': 'low frequency', 'period': round(period, 1)}
    else:
        description["frequency"] = {'type': 'no periodicity'}
        
    noise_p = [all_attribute_set['overall_attribute']['noise'][i] for i in attribute_set['noise']['attributes']]
    description["noise"] = {'type': np.random.choice(list(attribute_set['noise']['attributes']), p=np.array(noise_p)/sum(noise_p))}
    while True:
        if description["seasonal"]['type'] != "no periodic fluctuation" and description["noise"]['type'] not in ['almost no noise', 'low noise']:
            description["noise"] = {'type': np.random.choice(list(attribute_set['noise']['attributes']), p=np.array(noise_p)/sum(noise_p))}
        else:
            break
    if description["trend"]['type'] == "arima":
        description["noise"]["type"] = "almost no noise"
    
    # 确定季节性异常数量（与 generate_attributes_from_set 保持一致）
    if num_seasonal_anomalies is None:
        if description["seasonal"]['type'] != "no periodic fluctuation":
            # 有周期性时，可能有季节性异常
            num_seasonal_anomalies = np.random.choice([0, 1], p=[0.7, 0.3])
        else:
            # 无周期性时，不会有季节性异常
            num_seasonal_anomalies = 0
    
    description['num_seasonal_anomalies'] = num_seasonal_anomalies
    
    return description

def generate_seasonal_wave(period, amplitude_list, split_points, seq_len, wave_type=None, params_dict=None):
    # Time array
    t = np.linspace(1, seq_len, seq_len)
    data = np.zeros(seq_len)
    base_frequency = 1 / period

    # Amplitude series  
    amplitude_series = np.zeros(seq_len)
    for i in range(len(amplitude_list)):
        amplitude_series[split_points[i]:split_points[i + 1]] = amplitude_list[i]
    sliding_window = 5
    for i in range(seq_len - sliding_window):
        amplitude_series[i + sliding_window // 2] = np.mean(amplitude_series[i:i + sliding_window])

    if params_dict is None:  # when generating normal series is None, when generating abnormal series is not None
        # Generate random parameters
        if wave_type is None:
            wave_type = str(np.random.choice(['sin', 'square', 'triangle', 'wavelet'], p=[0.4, 0.1, 0.1, 0.4]))
        params_dict = {'wave_type': wave_type}

        if wave_type == 'sin':
            # Ensure upper bound > 2 even when period is small
            upper = max(3, min(max(int(period) // 6, 2), 10) + 1)
            num_harmonics = np.random.randint(2, upper)
            params_dict['num_harmonics'] = num_harmonics
            harmonics = []
            for n in range(1, num_harmonics + 1):
                phase = np.random.uniform(0, 2 * np.pi)
                amp_mod_depth = np.random.uniform(0, 0.05)
                mod_freq_factor = np.random.uniform(1, 3)
                mod_phase = np.random.uniform(0, 2 * np.pi)
                harmonics.append({
                    'phase': phase,
                    'amp_mod_depth': amp_mod_depth,
                    'mod_freq_factor': mod_freq_factor,
                    'mod_phase': mod_phase
                })
            params_dict['harmonics'] = harmonics
        elif wave_type == 'square':
            start = np.random.uniform(0, 0.3)
            duration = np.random.uniform(0.1, 0.3)
            params_dict['start'] = start
            params_dict['duration'] = duration
        elif wave_type == 'triangle':
            start = np.random.uniform(0, 0.3)
            duration = np.random.uniform(0.1, 0.6)
            params_dict['start'] = start
            params_dict['duration'] = duration
        elif wave_type == 'wavelet':
            params_dict['period'] = period
            num_families = np.random.randint(2, 4)
            wavelet_components = []
            # Expanded available_families to include more wavelet types
            available_families = all_wavelet_families
            for _ in range(num_families):
                family = np.random.choice(available_families)
                num_wavelets = np.random.randint(2, 4)
                wavelets = []
                for _ in range(num_wavelets):
                    s = np.random.uniform(period / 8, period / 2)
                    tau = np.random.uniform(0, period)
                    A = np.random.uniform(0.5, 1.0)
                    wavelets.append({'s': s, 'tau': tau, 'A': A})
                wavelet_components.append({'family': family, 'wavelets': wavelets})
            params_dict['wavelet_components'] = wavelet_components
    else:
        # Validate provided params_dict
        if 'wave_type' not in params_dict:
            raise ValueError("params_dict must contain 'wave_type'")
        wave_type = params_dict['wave_type']
        if wave_type == 'sin':
            if 'num_harmonics' not in params_dict or 'harmonics' not in params_dict:
                raise ValueError("For 'sin' wave, params_dict must contain 'num_harmonics' and 'harmonics'")
        elif wave_type in ['square', 'triangle']:
            if 'start' not in params_dict or 'duration' not in params_dict:
                raise ValueError(f"For '{wave_type}' wave, params_dict must contain 'start' and 'duration'")
        elif wave_type == 'wavelet':
            if 'period' not in params_dict or 'wavelet_components' not in params_dict:
                raise ValueError("For 'wavelet' wave_type, params_dict must contain 'period' and 'wavelet_components'")
        else:
            raise ValueError(f"Unsupported wave_type: {wave_type}")

    # Generate wave using params_dict
    if wave_type == 'sin':
        num_harmonics = params_dict['num_harmonics']
        harmonics = params_dict['harmonics']
        for n in range(1, num_harmonics + 1):
            harmonic_params = harmonics[n - 1]
            phase = harmonic_params['phase']
            amp_mod_depth = harmonic_params['amp_mod_depth']
            mod_freq_factor = harmonic_params['mod_freq_factor']
            mod_phase = harmonic_params['mod_phase']
            harmonic_amplitude = amplitude_series / n * (
                1 + amp_mod_depth * np.sin(mod_freq_factor * np.pi * t / seq_len + mod_phase))
            data += harmonic_amplitude * np.sin(2 * np.pi * base_frequency * n * t + phase)
    elif wave_type == 'square':
        start = params_dict['start']
        duration = params_dict['duration']
        for i in range(seq_len):
            cycle_pos = (t[i] % period) / period
            if start <= cycle_pos < start + duration:
                data[i] = amplitude_series[i]
            else:
                data[i] = 0.0
    elif wave_type == 'triangle':
        start = params_dict['start']
        duration = params_dict['duration']
        end = start + duration
        for i in range(seq_len):
            cycle_pos = (t[i] % period) / period
            if start <= cycle_pos < end:
                if cycle_pos < (start + end) / 2:
                    data[i] = amplitude_series[i] * 2 * (cycle_pos - start) / duration
                else:
                    data[i] = amplitude_series[i] * 2 * (end - cycle_pos) / duration
            else:
                data[i] = 0.0
    elif wave_type == 'wavelet':
        period = params_dict['period']
        wavelet_components = params_dict['wavelet_components']
        for component in wavelet_components:
            family = component['family']
            wavelets = component['wavelets']
            wavelet = pywt.Wavelet(family)
            wavefun_result = wavelet.wavefun(level=10)
            if len(wavefun_result) == 3:
                phi, psi, x = wavefun_result
                wavelet_func = psi
            elif len(wavefun_result) == 5:
                phi_d, psi_d, phi_r, psi_r, x = wavefun_result
                wavelet_func = psi_r
            else:
                raise ValueError("Unexpected wavefun output")
            psi_interp = interp1d(x, wavelet_func, kind='linear', bounds_error=False, fill_value=0)
            for wp in wavelets:
                s = wp['s']
                tau = wp['tau'] % int(period)
                A = wp['A']
                u = (t  % int(period) - tau) / s
                if random.random() < 0.5:
                    u = (t % int(period) - tau) / period * (x.max() - x.min()) + x.min()
                else:
                    scale_factor = random.uniform(2, 6)
                    u = (t % int(period) - tau) / period * (x.max() - x.min()) * scale_factor - scale_factor / 2 * (x.max() - x.min())
                # scale_factor = 4
                # u = (t % int(period) - tau) / period * (x.max() - x.min()) * scale_factor - scale_factor / 2 * (x.max() - x.min())
                psi_values = psi_interp(u)
                data += A / np.sqrt(s) * psi_values

    # Normalize data
    if data.max() > data.min():
        data = data / (data.max() - data.min() + 1e-7) * max(amplitude_list)
    data -= np.mean(data)

    return data, params_dict


def generate_sin_noise(amplitude, seq_len):
    # Time array
    t = np.linspace(0, seq_len, seq_len)
    data = np.zeros(seq_len)

    num_harmonics = 200
    for n in range(1, num_harmonics + 1):
        phase = np.random.uniform(0, 2 * np.pi)
        cur_freq = np.random.uniform(50 / seq_len, 200 / seq_len)
        data += np.sin(cur_freq * t + phase) * np.random.uniform(0.3, 1.0)

    # normalize to amplitude
    data = data / (data.max() - data.min() + 1e-7) * amplitude
    data -= np.mean(data)

    return data

def generate_ts_change(length: int, amplitude: float, add_random_noise: bool=True):
    x = np.arange(length) / length
    func = random.choice([
        lambda x: x ** 2,
        lambda x: np.sin(x * np.pi / 2),
        lambda x: x,
        lambda x: 1.0 - (1.0 - x) ** 2
    ])
    cur_value = func(x)

    if add_random_noise:
        # Randomly add noise
        if random.random() > 0.8 and length > 3:
            cur_value += np.random.uniform(-1.0, 1.0, length) * np.random.uniform(0.1, 0.3)

    cur_value = cur_value / (cur_value.max() - cur_value.min() + 1e-7) * amplitude

    return cur_value

def generate_spike(amplitude: float):
    rise_length = np.random.choice([1, 2, 3], p = [0.8, 0.15, 0.05])
    fall_length = np.random.choice([1, 2, 3], p = [0.8, 0.15, 0.05])
    peak_length = np.random.choice([0, 1, 2], p = [0.96, 0.03, 0.01])

    result = np.zeros(rise_length + fall_length + peak_length, dtype=np.float32)
    result[:rise_length] += generate_ts_change(rise_length, amplitude)
    result[rise_length:] += amplitude
    result[rise_length + peak_length:] += generate_ts_change(fall_length, -amplitude)
    
    return result


def generate_background_periodic_spikes(seq_len: int, overall_amplitude: float):
    background_signal = np.zeros(seq_len, dtype=np.float32)
    metadata = {
        "enabled": False,
        "count": 0
    }

    if seq_len < BACKGROUND_SPIKE_MIN_PERIOD or overall_amplitude <= 0:
        return background_signal, metadata
    if random.random() >= BACKGROUND_PERIODIC_SPIKE_PROB:
        return background_signal, metadata

    period_min = max(BACKGROUND_SPIKE_MIN_PERIOD, int(round(seq_len / 500.0)))
    period_max = max(period_min + 1, int(round(seq_len / 50.0)))
    period = random.randint(period_min, period_max)

    raw_width = int(round(period * random.uniform(BACKGROUND_SPIKE_WIDTH_RATIO_MIN, BACKGROUND_SPIKE_WIDTH_RATIO_MAX)))
    raw_width = max(BACKGROUND_SPIKE_WIDTH_MIN, min(raw_width, BACKGROUND_SPIKE_WIDTH_MAX))
    safe_width_cap = max(BACKGROUND_SPIKE_WIDTH_MIN, int(np.floor(period * BACKGROUND_SPIKE_WIDTH_PERIOD_CAP)))
    total_width = min(raw_width, safe_width_cap)
    total_width = max(BACKGROUND_SPIKE_WIDTH_MIN, total_width)

    direction = 1 if random.random() >= 0.5 else -1
    base_amplitude = random.uniform(BACKGROUND_SPIKE_BASE_AMP_MIN, BACKGROUND_SPIKE_BASE_AMP_MAX) * overall_amplitude
    jitter_bound = BACKGROUND_SPIKE_JITTER_RATIO * overall_amplitude
    offset = random.randint(0, max(0, period - 1))

    positions = []
    amplitudes = []

    for anchor in range(offset, seq_len - total_width + 1, period):
        jitter = random.randint(-1, 1)
        spike_start = min(max(0, anchor + jitter), seq_len - total_width)
        if positions and spike_start < positions[-1] + total_width:
            continue

        spike_amplitude = base_amplitude + random.uniform(-jitter_bound, jitter_bound)
        spike_amplitude = max(0.1 * overall_amplitude, spike_amplitude)
        signed_amplitude = direction * spike_amplitude

        peak_length = 1 if total_width >= 4 and random.random() < 0.2 else 0
        max_rise_length = max(1, total_width - peak_length - 1)
        rise_length = int(round(total_width * random.uniform(0.25, 0.40)))
        rise_length = max(1, min(rise_length, max_rise_length))
        fall_length = total_width - rise_length - peak_length
        if fall_length < 1:
            fall_length = 1
            rise_length = max(1, total_width - peak_length - fall_length)

        spike = np.zeros(total_width, dtype=np.float32)
        spike[:rise_length] += generate_ts_change(rise_length, signed_amplitude, add_random_noise=False)
        spike[rise_length:] += signed_amplitude
        spike[rise_length + peak_length:] += generate_ts_change(fall_length, -signed_amplitude, add_random_noise=False)

        background_signal[spike_start:spike_start + total_width] += spike
        positions.append(int(spike_start))
        amplitudes.append(float(spike_amplitude))

    if not positions:
        return background_signal, metadata

    metadata = {
        "enabled": True,
        "direction": "positive" if direction > 0 else "negative",
        "period": int(period),
        "period_range": [int(period_min), int(period_max)],
        "width": int(total_width),
        "base_amplitude": round(float(base_amplitude), 3),
        "jitter_bound": round(float(jitter_bound), 3),
        "count": len(positions),
        "positions": positions,
        "amplitude_range": [
            round(float(min(amplitudes)), 3),
            round(float(max(amplitudes)), 3)
        ]
    }
    return background_signal, metadata


def apply_background_periodic_noise_modulation(noise: np.ndarray, attribute_pool: dict):
    seq_len = len(noise)
    metadata = {
        "enabled": False,
        "count": 0
    }

    frequency = attribute_pool.get("frequency", {})
    period = frequency.get("period", 0)
    if frequency.get("type") == "no periodicity" or period is None or period <= 0:
        return noise, metadata
    if random.random() >= BACKGROUND_PERIODIC_NOISE_MODULATION_PROB:
        return noise, metadata

    period_int = max(1, int(round(period)))
    num_cycles = seq_len // period_int
    if num_cycles < 2 or period_int < 2:
        return noise, metadata

    segment_length = int(round(
        period_int * random.uniform(BACKGROUND_NOISE_SEGMENT_RATIO_MIN, BACKGROUND_NOISE_SEGMENT_RATIO_MAX)
    ))
    segment_length = max(1, min(segment_length, period_int - 1))
    segment_offset = random.randint(0, period_int - segment_length)
    multiplier = float(np.clip(
        random.normalvariate(BACKGROUND_NOISE_MULTIPLIER_MEAN, BACKGROUND_NOISE_MULTIPLIER_STD),
        BACKGROUND_NOISE_MULTIPLIER_MIN,
        BACKGROUND_NOISE_MULTIPLIER_MAX,
    ))

    modulated_noise = noise.copy()
    affected_segments = []
    for cycle_idx in range(num_cycles):
        start = cycle_idx * period_int + segment_offset
        end = start + segment_length
        modulated_noise[start:end] *= multiplier
        affected_segments.append((int(start), int(end)))

    metadata = {
        "enabled": True,
        "period": int(period_int),
        "num_cycles": int(num_cycles),
        "segment_offset": int(segment_offset),
        "segment_length": int(segment_length),
        "multiplier": round(multiplier, 3),
        "count": len(affected_segments),
        "segments": affected_segments,
        "mode": "amplify" if multiplier > 1.0 else ("shrink" if multiplier < 1.0 else "unchanged"),
    }
    return modulated_noise, metadata


def generate_noise(attribute_pool, y, overall_amplitude_, seq_len):
    max_change = np.abs(np.max(y) - np.min(y))
    noise_level = attribute_pool["noise"]['type']
    if 'amplitude' in attribute_pool['seasonal'] and attribute_pool['seasonal']['amplitude'] != 0.0:
        overall_amplitude = 5 * attribute_pool['seasonal']['amplitude']
    elif 'amplitude' in attribute_pool['trend'] and attribute_pool['trend']['amplitude'] != 0.0:
        overall_amplitude = 5 * attribute_pool['trend']['amplitude']
    else:
        overall_amplitude = overall_amplitude_
    overall_amplitude = np.abs(random.normalvariate(overall_amplitude, overall_amplitude / 5))

    if noise_level == "almost no noise":
        std = 0.003 * overall_amplitude
        noise = np.random.normal(0, std, seq_len)
        attribute_pool["noise"]["std"] = round(std, 3)
        attribute_pool["noise"]["detail"] = (
            f"整体噪声标准差约为{std:.2f}，"
            "与曲线的整体变化相比非常小。"
            "曲线整体平滑，几乎没有噪声。"
        )
    elif noise_level == "low noise":
        std = 0.01 * overall_amplitude
        noise = np.random.normal(0, std, seq_len)
        attribute_pool["noise"]["std"] = round(std, 3)
        attribute_pool["noise"]["detail"] = (
            f"存在低水平随机噪声，标准差为{std:.2f}。"
        )
    elif noise_level in ["moderate noise", "high noise"]:
        if noise_level == "moderate noise":
            base_std = 0.02 * overall_amplitude
            num_segments_max = 2
            amp_range = (1.0, 3.0)
        elif noise_level == "high noise":
            base_std = 0.03 * overall_amplitude
            num_segments_max = 3
            amp_range = (1.0, 5.0)

        # 对于 "high noise"，在特定条件下生成正弦噪音
        if (noise_level == "high noise" and random.random() > 0.5 and
                max_change > overall_amplitude / 2 and
                attribute_pool["frequency"]['type'] == "no periodicity"):
            noise = generate_sin_noise(0.2 * overall_amplitude, seq_len)
            noise += np.random.normal(0, 0.01 * overall_amplitude, seq_len)
            std = round(float(np.std(noise)), 3)
            attribute_pool["noise"]["detail"] = (
                "存在不规则的波动噪声，表明曲线嘈杂："
            )
        else:
            std = base_std
            noise = np.random.normal(0, std, seq_len)
            attribute_pool["noise"]["detail"] = (
                f"存在随机噪声，基础标准差为{std:.2f}，"
                f"表明{noise_level}："
            )

        # 为 "moderate noise" 和 "high noise" 应用噪音片段
        num_noise_segments = random.randint(1, num_segments_max)
        attribute_pool["noise"]["segments"] = []
        noise_segments = generate_split_points(seq_len, num_noise_segments)
        for i in range(num_noise_segments):
            noise_start = noise_segments[i]
            noise_end = noise_segments[i + 1]
            noise_std_amp = np.random.uniform(*amp_range)
            noise[noise_start:noise_end] *= noise_std_amp
            segment_std = noise_std_amp * std
            attribute_pool["noise"]["segments"].append({
                "position_start": noise_start,
                "position_end": noise_end,
                "amplitude": round(segment_std, 2),
                "description": (
                    f"噪声标准差为{segment_std:.2f}，"
                    f"位于第{noise_start}点到第{noise_end}点之间"
                )
            })
            attribute_pool["noise"]["detail"] += (
                f"噪声标准差为{segment_std:.2f}，"
                f"位于第{noise_start}点到第{noise_end}点之间，"
            )
        attribute_pool["noise"]["detail"] = attribute_pool["noise"]["detail"][:-2] + ". "
    else:
        raise ValueError("Unknown noise type")

    noise, modulation_metadata = apply_background_periodic_noise_modulation(noise, attribute_pool)
    attribute_pool["background_periodic_noise_modulation"] = modulation_metadata
    if modulation_metadata["enabled"]:
        attribute_pool["noise"]["detail"] += (
            f"周期性噪声调制每{modulation_metadata['period']}个点重复一次，"
            f"每个周期影响{modulation_metadata['segment_length']}个点，"
            f"倍数为{modulation_metadata['multiplier']:.2f}。"
        )
    else:
        attribute_pool["background_periodic_noise_modulation"] = {
            "enabled": False,
            "count": 0
        }

    return noise


# def find_high_variance_subinterval(data, start, end, sub_len, window_size=3, variance_threshold=0.01):
#     candidate_starts = []
#     for i in range(start, end - sub_len + 1):
#         sub_interval = data[i:i + sub_len]
#         is_valid = True
#         for j in range(0, sub_len - window_size + 1):
#             window = sub_interval[j:j + window_size]
#             var = np.mean(window ** 2)
#             if var <= variance_threshold:
#                 is_valid = False
#                 break
#         if is_valid:
#             candidate_starts.append(i)

#     if candidate_starts:
#         return random.choice(candidate_starts), sub_len
#     else:
#         return find_high_variance_subinterval(data, start, end, int(sub_len * 0.9))


def find_high_variance_subinterval(data, start, end, sub_len, window_size=3, variance_threshold=0.01):
    if sub_len <= 0:
        return start, 1
    
    candidate_starts = []
    
    # Vectorized computation for all possible subintervals
    for i in range(start, end - sub_len + 1):
        sub_interval = data[i:i + sub_len]
        
        # Vectorized sliding window variance computation
        if len(sub_interval) < window_size:
            continue
            
        # Create sliding windows using array slicing
        windows = np.array([sub_interval[j:j + window_size] for j in range(len(sub_interval) - window_size + 1)])
        
        # Compute variance for all windows at once
        window_vars = np.mean(windows ** 2, axis=1)
        
        # Check if all windows meet the variance threshold
        if np.all(window_vars > variance_threshold):
            candidate_starts.append(i)
    
    if candidate_starts:
        return random.choice(candidate_starts), sub_len
    else:
        if sub_len > 1:
            return find_high_variance_subinterval(data, start, end, int(sub_len * 0.9), window_size, variance_threshold)
        else:
            return start, 1

def rand_union(a: float, b: float, c: float, d: float) -> float:
    len1 = b - a
    len2 = d - c
    total = len1 + len2
    r = random.random() * total
    if r < len1:
        return a + r
    else:
        return c + (r - len1)

def generate_random_intervals(n: int, num_generated: Optional[int]=None, min_len: int=1) -> list[tuple[int, int]]:
    """ Generate random intervals within a range of n.
    Args:
        n (int): The upper limit of the range.
        num_generated (int, optional): The number of intervals to generate. Defaults to None, which generates a random number of intervals.
        min_len (int, optional): The minimum length of each interval. Defaults to 1.
    Returns:
        list[tuple[int, int]]: A list of tuples representing the start index and length of each interval.
    """

    assert n >= 0, "n must be non-negative"

    if n < 1:
        return []
    
    # Ensure min_len is valid
    min_len = max(1, min(min_len, n))

    if num_generated is None:
        num_tuples = random.randint(1, 2)
    else:
        num_tuples = num_generated

    # If min_len covers the full range, return a single interval.
    if min_len >= n:
        return [(0, n)] if num_tuples >= 1 else []
    
    max_attempts = 20 
    for _ in range(max_attempts):
        # Allow max_len to be at least min_len, but cap at n
        max_len = max(n // 4 + 1, min_len)
        if max_len > n:
            max_len = n
            
        intervals = []
        occupied = [False] * n
        total_len = 0
        valid_generation = True

        for _ in range(num_tuples):
            scale_factor = 2
            # Generate length in range [min_len, max_len]
            # Using the same distribution shape but shifted
            range_size = max_len - min_len + 1
            rand_offset = int(np.floor((random.random()**scale_factor) * range_size))
            len_sample = min_len + rand_offset
            
            length = min(len_sample, max_len)

            if total_len + length >= n:
                valid_generation = False
                break
            
            possible_k = [
                i for i in range(n - length + 1) 
                if not any(occupied[i : i + length])
            ]

            if not possible_k:
                valid_generation = False
                break

            k = random.choice(possible_k)

            if k + length > n or any(occupied[k : k + length]):
                valid_generation = False
                break
            
            for i in range(k, k + length):
                occupied[i] = True
            
            intervals.append((k, length))
            total_len += length

        if valid_generation and total_len < n:
            return intervals

    return []


def generate_seasonal(attribute_pool, overall_amplitude, seq_len, num_seasonal_anomalies=None):
    y_normal = np.zeros(seq_len)
    y_abnormal = np.zeros(seq_len)
    if "no period" not in attribute_pool["seasonal"]['type']:
        # Determine wave type
        if attribute_pool["seasonal"]['type'] == "periodic fluctuation":
            wave_type = None
        else:
            wave_type = attribute_pool["seasonal"]["type"].split(" ")[0]

        # Set amplitude and split points for the entire sequence
        if 'amplitude' not in attribute_pool['seasonal']:
            num_seasonal = random.randint(1, 3) if 'ENABLE_MULTIPLE_SEASONAL' in globals() and ENABLE_MULTIPLE_SEASONAL else 1
            amp = [random.uniform(1.0, 2.0) * overall_amplitude for _ in range(num_seasonal)]
            split_points = sorted([0] + [random.randint(0, seq_len) for _ in range(num_seasonal - 1)] + [seq_len])
        else:
            amp = [attribute_pool['seasonal']['amplitude']]
            split_points = [0, seq_len]

        # Generate normal seasonal wave for the entire sequence
        period = attribute_pool['frequency']['period']
        normal_wave, params_dict = generate_seasonal_wave(
            period, amp, split_points, seq_len, wave_type
        )

        y_normal = copy.deepcopy(normal_wave)
        y_abnormal = copy.deepcopy(normal_wave)

        # Determine anomaly periods
        num_cycles = int(np.floor(seq_len / period))
        min_points = max(1, seq_len // 30)

        # Guard against invalid period
        if period <= 0:
            return y_normal, y_abnormal

        # Calculate minimum cycles needed to cover at least min_points
        min_cycles_needed = max(1, int(np.ceil(min_points / period)))

        if num_cycles < min_cycles_needed:
            anomaly_cycle_indices = []
        else:
            anomaly_cycle_indices = generate_random_intervals(
                num_cycles, num_seasonal_anomalies, min_len=min_cycles_needed
            )

        # Prepare anomaly type selection based on wave_type
        select_anomaly_type = None
        if "seasonal_anomalies" in attribute_pool and attribute_pool["seasonal_anomalies"]:
            print("Here are the available seasonal anomaly types:")
            print(next(iter(attribute_pool["seasonal_anomalies"][0].keys())))
            # sys.exit()
            select_anomaly_type = next(iter(attribute_pool["seasonal_anomalies"][0].keys()))
            select_anomaly_type = next(iter(attribute_pool["seasonal_anomalies"][0][select_anomaly_type].keys()))
        attribute_pool["seasonal_anomalies"] = []

        valid_anomalies = all_attribute_set["seasonal_anomalies"]["common"].copy()
        if wave_type in all_attribute_set["seasonal_anomalies"]:
            valid_anomalies.update(all_attribute_set["seasonal_anomalies"][wave_type])
        anomaly_types = list(valid_anomalies.keys())
        anomaly_weights = list(valid_anomalies.values())
        total_weight = sum(anomaly_weights)
        anomaly_probs = [w / total_weight for w in anomaly_weights]

        for k, len_ in anomaly_cycle_indices:
            start = int(k * period)
            end = min(int((k + len_) * period), seq_len)
            segment_length = end - start
            segment_idx = next((i for i, sp in enumerate(split_points[1:]) if sp > start), len(amp) - 1)
            cur_amp = amp[segment_idx]

            # Select anomaly subinterval length
            upper_bound = max(1, int(period * len_))
            if upper_bound < min_points or segment_length < min_points:
                continue

            lower_bound = max(1, int(0.2 * period * len_), min_points)
            if lower_bound > upper_bound:
                lower_bound = upper_bound
            
            anomaly_len = random.randint(lower_bound, upper_bound)

            if anomaly_len > segment_length:
                anomaly_len = segment_length

            anomaly_start_idx, anomaly_len = find_high_variance_subinterval(normal_wave, start, end, anomaly_len)
            if anomaly_len < min_points:
                anomaly_len = min_points
                anomaly_start_idx = random.randint(start, end - min_points)
            anomaly_end_idx = min(anomaly_start_idx + anomaly_len, seq_len)

            # Select anomaly type
            anomaly_type = select_anomaly_type if select_anomaly_type else str(
                np.random.choice(anomaly_types, p=anomaly_probs)
            )
            if anomaly_type == "none":
                continue

            # Copy params_dict for modification
            anomaly_params_dict = copy.deepcopy(params_dict)

            # Generate anomaly waveform for the entire cycle, apply to subinterval
            if anomaly_type == "waveform_change" and wave_type == 'sin':
                anomaly_wave_type = random.choice(["square", "triangle"])
                
                # 【修复核心 1】：参数解绑与真正的全局时间对齐
                # 不要传入 anomaly_params_dict，让底层的方波/三角波自动生成自己需要的专属参数 (start, duration)
                # 生成长度直接给到 end，这样新波形底层的 t 就会和全局时间的 t 完美一致，实现绝对的相位对齐
                anomaly_wave_full, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, end], end, anomaly_wave_type
                )
                
                # 【修复核心 2】：精准截取异常窗口
                # 从生成的完整波形中，只抠出我们需要的那个时间段
                anomaly_wave = anomaly_wave_full[start:end]
                
                # 【修复核心 3】：无缝缝合 (Cross-fading)
                # 消除正弦波和方波交接处的任何垂直断层
                fade_len = max(int(segment_length * 0.1), 3)
                if segment_length > fade_len * 2:
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    
                    # 左边界：正弦波平滑退场，方波/三角波平滑进场
                    anomaly_wave[:fade_len] = (normal_wave[start : start + fade_len] * fade_out) + \
                                              (anomaly_wave[:fade_len] * fade_in)
                                              
                    # 右边界：方波/三角波平滑退场，正弦波平滑回归
                    anomaly_wave[-fade_len:] = (normal_wave[end - fade_len : end] * fade_in) + \
                                               (anomaly_wave[-fade_len:] * fade_out)
                                               
                anomaly_details = f"季节性波形变化异常，使用边界交叉淡入淡出无缝将正弦波变形为{anomaly_wave_type}波"

            elif anomaly_type == "frequency_change":
                # scale_factor 代表周期的缩放倍数
                # < 1: 周期变短，频率变高 (被压缩)
                # > 1: 周期变长，频率变低 (被拉伸)
                scale_factor = rand_union(0.2, 0.6, 1.5, 3.0)
                
                # 1. 计算我们需要从原波形中“借”多长的数据
                source_len = int(segment_length / scale_factor)
                
                # 安全保护：如果需要借的数据超出了正常波形的结尾，就截断它
                available_len = len(normal_wave) - start
                if source_len > available_len:
                    source_len = available_len
                    
                # 2. 从正常波形中提取源片段
                # 【关键点】：强制从 start 开始提取，保证左边界绝对连续！
                source_segment = normal_wave[start : start + source_len]
                
                # 3. 时间扭曲 (Time Warping)：利用插值将 source_segment 挤压/拉伸到 segment_length 长度
                original_time = np.linspace(0, 1, source_len)
                target_time = np.linspace(0, 1, segment_length)
                anomaly_wave = np.interp(target_time, original_time, source_segment)
                
                # 4. 右边界保护 (Cross-fading 淡出融合)
                # 左边界已经完美衔接，但右边界在挤压/拉伸后大概率对不上。
                # 我们拿出最后 10% 的长度做一个平滑的淡出融合，消除右侧的断崖
                fade_len = max(int(segment_length * 0.1), 3)
                if segment_length > fade_len * 2:
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    
                    # 将异常波形的尾部与原来正常波形的尾部进行渐变融合
                    anomaly_wave[-fade_len:] = (anomaly_wave[-fade_len:] * fade_out) + \
                                               (normal_wave[end - fade_len : end] * fade_in)
                
                anomaly_details = f"连续频率变化异常，以{scale_factor:.2f}倍时间扭曲信号，相位完美对齐"

            elif anomaly_type == "phase_shift" and wave_type == 'sin':
                # 1. 决定时间轴的滑动比例（避开 0 和 1 这种没有变化的整数周期）
                # 我们选择让波形滑动 0.3 到 0.7 个周期的时间，错位感最强烈
                shift_fraction = random.uniform(0.3, 0.7)
                
                # 转化为具体的数据点个数
                shift_points = int(period * shift_fraction)
                
                # 2. 从原本完美的正常背景中提取这部分波形
                original_segment = normal_wave[start:end]
                
                # 3. 核心物理重构：时间轴滑动 (Rolling)
                # 这就像是在转动一个密码锁的滚轮，波形的结构被100%保留，仅仅是发生了错位
                anomaly_wave = np.roll(original_segment, shift_points)
                
                # 4. 消除断崖：首尾交叉渐变缝合 (Cross-fading)
                # 让时间滑动的突兀感变成一个“快速但平滑的过渡”
                fade_len = max(int(segment_length * 0.1), 3)
                if segment_length > fade_len * 2:
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    
                    # 左侧边缘缝合：原来的正常轨迹平滑淡出，错位的轨迹平滑淡入
                    anomaly_wave[:fade_len] = (normal_wave[start : start + fade_len] * fade_out) + \
                                              (anomaly_wave[:fade_len] * fade_in)
                                              
                    # 右侧边缘缝合：错位的轨迹平滑淡出，让位给未来的正常轨迹
                    anomaly_wave[-fade_len:] = (normal_wave[end - fade_len : end] * fade_in) + \
                                               (anomaly_wave[-fade_len:] * fade_out)
                
                anomaly_details = f"严格结构保持的相位移异常，将时间轴滚动{shift_fraction:.2f}个周期，边界交叉淡入淡出"

            elif anomaly_type == "add_harmonic" and wave_type == 'sin':
                # 保持原有的保护机制：防止谐波加得太多导致程序崩溃
                if len(anomaly_params_dict['harmonics']) < max(1, min(int(period) // 6, 10)):
                    
                    # 1. 第一步：先老老实实生出原本该有的“正常波形”段
                    anomaly_wave, _ = generate_seasonal_wave(
                        period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                    )
                    
                    # 2. 第二步：强行注入一个破坏性的异常谐波（非整数倍频）
                    current_num_harmonics = anomaly_params_dict.get('num_harmonics', 1)
                    
                    # 生成真实的机械故障特征：非整数倍的拍频 (例如基频的 1.2 到 3.8 倍之间)
                    abnormal_n = current_num_harmonics + random.uniform(1.2, 3.8) 
                    abnormal_phase = random.uniform(0, 2 * np.pi)
                    
                    # 给予足够“撕裂”背景底噪的振幅 (绝对不除以 n，直接给到基波的 40%~70%)
                    abnormal_amp = cur_amp * random.uniform(0.4, 0.7) 
                    
                    # 3. 第三步：生成异常频段并叠加
                    # 创建与当前片段等长的时间轴
                    t_abnormal = np.linspace(1, segment_length, segment_length)
                    
                    # 【关键细节】：为了防止异常在开始和结束时突然“断崖式”出现，引入平滑的汉宁窗包络
                    envelope = np.hanning(segment_length)
                    
                    # 将这个破坏性的非整数倍高频波，强行叠加到原本正常的波形上
                    anomaly_wave += abnormal_amp * np.sin(2 * np.pi * (1/period) * abnormal_n * t_abnormal + abnormal_phase) * envelope
                    
                    # 4. 第四步：更新配置字典（为了保证后续代码不报错，象征性地记录一下）
                    anomaly_params_dict['num_harmonics'] += 1
                    new_harmonic = {
                        'phase': abnormal_phase,
                        'amp_mod_depth': 0.0,
                        'mod_freq_factor': 1.0,
                        'mod_phase': 0.0
                    }
                    anomaly_params_dict['harmonics'].append(new_harmonic)
                    
                    anomaly_details = f"高能非整数谐波添加异常（频率倍数：{abnormal_n:.2f}，振幅比：{abnormal_amp/cur_amp:.2f}），使用汉宁包络"
                else:
                    # 如果谐波已经多到加不进去了，就保持原样
                    anomaly_wave = normal_wave[start:end]
                    anomaly_details = "An attempted seasonal harmonic addition anomaly, with no change due to the maximum harmonic count being reached"

            elif anomaly_type == "remove_harmonic" and wave_type == 'sin':
                if len(anomaly_params_dict['harmonics']) > 0:
                    # 1. 先生出完整、正常的片段（保留所有交响乐器的声音）
                    wave_normal, _ = generate_seasonal_wave(
                        period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                    )
                    
                    # 2. 精准打击：绝不碰运气，只剔除能量最大、最显眼的那个谐波（索引为 0）
                    removed_harmonic = anomaly_params_dict['harmonics'].pop(0)
                    anomaly_params_dict['num_harmonics'] -= 1
                    
                    # 3. 生成残缺的波形（失去了主谐波的病态声音）
                    wave_abnormal, _ = generate_seasonal_wave(
                        period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                    )
                    
                    # 4. 物理级平滑过渡：交叉淡入淡出 (Cross-fade)
                    # 真实世界中频率的消失是由于阻尼衰减，是一个渐变的过程
                    # hanning 窗在两端是 0，中间是 1
                    envelope = np.hanning(segment_length)
                    
                    # 魔法发生的地方：两端保留正常波形，中间平滑过渡到异常波形，然后再平滑恢复正常
                    anomaly_wave = wave_normal * (1 - envelope) + wave_abnormal * envelope
                    
                    anomaly_details = "A physical harmonic suppression anomaly, smoothly fading out the most energetic harmonic using a Hanning window cross-fade."
                else:
                    # 如果没有多余的谐波可删，就保持原样
                    anomaly_wave = normal_wave[start:end]
                    anomaly_details = "An attempted seasonal harmonic removal anomaly, with no change as no extra harmonics remain."

            elif anomaly_type == "modify_harmonic_phase" and wave_type == 'sin':
                # 1. 先生出一段完整、完美的交响乐（基础波形）
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 2. 制造真实的全局“相位跃变/信号骨折 (Phase Jump)”
                t = np.arange(segment_length)
                
                # 随机选择在异常片段的中段位置发生“断裂”
                break_point = int(segment_length * random.uniform(0.3, 0.7))
                
                # 设定强烈的相位平移量（最好是接近半个周期 180度/π，这样的“骨折”错位感最强）
                # 平移量在 1/3 到 2/3 个周期之间
                phase_shift_steps = period * random.uniform(0.33, 0.66)
                
                # 3. 构造“骨折”的时间轴
                distorted_t = np.copy(t)
                # 让断点之后的时间轴瞬间暴增一个偏移量，强行跳过一段波形
                distorted_t[break_point:] += phase_shift_steps
                
                # 4. 重新采音（强行拼接）
                # 此时在 break_point 处，波形会出现一个极其尖锐的不连续断口
                anomaly_wave = np.interp(distorted_t, t, anomaly_wave)
                
                # 5. 【点睛之笔：物理真实感】
                # 在真实的电路或机械系统中，发生瞬间相位反转时，一定会伴随着高频的“电气毛刺 (Ringing Effect)”或震荡
                # 我们在断点处注入一个快速衰减的局部震荡波
                ringing_length = min(15, segment_length - break_point)
                if ringing_length > 0:
                    # 生成一个振幅为基波 30%、极速衰减的高频毛刺
                    ringing = np.exp(-np.arange(ringing_length) * 0.4) * np.sin(np.arange(ringing_length) * np.pi) * (cur_amp * 0.3)
                    anomaly_wave[break_point:break_point+ringing_length] += ringing
                
                anomaly_details = f"全局相位跳变异常，在第{break_point}步断裂波形，相位偏移{phase_shift_steps:.1f}步，跳变后出现振铃效应"

            elif anomaly_type == "modify_harmonic_amp_mod" and wave_type == 'sin':
                # 1. 先生出原本完美、正常的整段波形（包含了基波和所有谐波的完整交响乐）
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 2. 制造真实的“振幅调制 (AM)”异常，直接作用于全局！
                # 设定调制的深度：0.5 到 0.9（意味着波形最细的地方，振幅会被强行压缩掉 50% 到 90%！）
                mod_depth = random.uniform(0.5, 0.9)
                
                # 设定调制的频率：创造出肉眼可见的"鼓包"（拍频效应）
                # 鼓包的周期设为这段异常长度的 1/2 到 1/4 左右，这样这段异常里会出现 2 到 4 个明显的“糖果状”收缩
                mod_period = segment_length / random.uniform(2.0, 4.0)
                t_mod = np.arange(segment_length)
                
                # 3. 生成调制包络 (Modulation Envelope)
                # 使用 np.sin()**2 构造一个在 1 和 (1 - mod_depth) 之间震荡的包络线
                envelope = 1.0 - mod_depth * np.sin(np.pi * t_mod / mod_period)**2
                
                # 4. 【核心动作】：用包络线去“掐”正常的波形
                anomaly_wave = anomaly_wave * envelope
                
                anomaly_details = f"严重全局振幅调制异常，调制深度{mod_depth:.2f}，视觉上将波形挤压成纺锤形"
            
            elif anomaly_type == "modify_harmonic_mod_freq" and wave_type == 'sin':
                # 1. 第一步：先老老实实生出完美的整段正常交响乐（基础波形）
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 2. 第二步：制造真实的全局频率调制（FM）——“手风琴效应”
                t = np.arange(segment_length)
                
                # 调制周期参数：让波形在这段异常期间内，经历 2 到 5 次的“挤压-拉伸”循环
                mod_cycles = random.uniform(2.0, 5.0)
                
                # 时间轴最大扭曲量：决定了波形被拉扯的严重程度
                # 设为基础周期的 15% 到 35%，能够产生极其明显的局部变密和变疏的视觉效果
                max_time_shift = period * random.uniform(0.15, 0.35)
                
                # 引入汉宁窗作为包络线，让这种频率失常“悄悄开始，中间达到顶峰，最后平滑恢复”
                envelope = np.hanning(segment_length)
                
                # 3. 第三步：构造扭曲后的时间轴
                # 原本时间是匀速流逝的，现在加上了一个震荡的、带包络的偏移量
                time_distortion = max_time_shift * np.sin(2 * np.pi * mod_cycles * t / segment_length) * envelope
                distorted_t = t + time_distortion
                
                # 4. 第四步：重新“采音”（核心魔法）
                # 使用 np.interp (线性插值)，根据这个忽快忽慢的新时间轴，去原本完美的波形里提取数据
                # 这样就能把均匀的波形变成极其真实的“手风琴”形态！
                anomaly_wave = np.interp(distorted_t, t, anomaly_wave)
                
                anomaly_details = f"全局频率调制异常（手风琴效应），导致动态相位/频率偏移高达{max_time_shift:.1f}个时间步"

            elif anomaly_type == "modify_harmonic_mod_phase" and wave_type == 'sin':
                # 1. 先生出原本完美同步的基础波形
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 2. 制造真实的“相位滑移 / 失步 (Phase Slip)”异常
                t = np.arange(segment_length)
                
                # 设定相位错位量：强行让波形平移 1/4 到 1/2 个周期，制造出明显的波峰波谷错乱
                phase_shift_amount = period * random.uniform(0.25, 0.5) 
                
                # 3. 构造“极速跃迁”过程
                # 真实的物理失步不是瞬间完成的，而是有一个极短暂的“卡顿-重连”过程
                # 我们用 Sigmoid 函数来模拟这个跃迁过程，让失步发生在这段数据的正中间
                mid_point = segment_length / 2
                steepness = 0.5  # 跃迁陡峭度，越大代表卡顿越突然
                transition = 1 / (1 + np.exp(-steepness * (t - mid_point)))
                
                # 动态时间轴：前半段正常时间，中间经历时间轴的断层撕裂，后半段带着固定的相位差继续运行
                distorted_t = t + phase_shift_amount * transition
                
                # 4. 重新采音 (重采样)
                anomaly_wave = np.interp(distorted_t, t, anomaly_wave)
                
                # 5. 【物理细节】：失步瞬间通常伴随着能量耗散（比如电机卡顿时的转速微跌）
                # 我们在跃迁中心加一个极小的局部包络“凹陷”，让这个异常的质感拉满
                dip_envelope = 1.0 - 0.3 * np.exp(-0.05 * (t - mid_point)**2)
                anomaly_wave *= dip_envelope
                
                anomaly_details = f"全局相位滑移异常，导致突然的同步丢失，波形偏移{phase_shift_amount:.1f}个时间步，伴随能量下降"

            elif anomaly_type == "pulse_shift" and wave_type in ['square', 'triangle']:
                # 【核心修改】：废弃原来的小幅平移 (-0.3~-0.1, 0.1~0.3)
                # 强制让它平移将近半个周期（0.4 到 0.6），这在物理上叫做“相位反转”
                # 这样可以 100% 保证原本的波峰移到了波谷区，原本的波谷被波峰填满，杜绝重叠陷阱。
                shift_magnitude = random.uniform(0.4, 0.6)
                direction = random.choice([-1, 1])
                shift = shift_magnitude * direction
                
                anomaly_params_dict['start'] = (anomaly_params_dict['start'] + shift) % 1
                
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                anomaly_details = f"季节性脉冲移位异常，深度偏移相位{shift:.2f}，强力打破节奏"

            elif anomaly_type == "pulse_width_modulation" and wave_type in ['square', 'triangle']:
                original_duration = anomaly_params_dict['duration']

                # 抛弃温和的微调，50% 概率变成“极窄的针”，50% 概率变成“极宽的砖”
                if random.random() > 0.5:
                    # 策略 A：极端压缩（占空比降到极低）
                    # 强制压缩到原宽度的 10% 到 20%
                    new_duration = original_duration * random.uniform(0.1, 0.2)
                    # 设置底线，防止宽度变成 0 导致信号完全消失
                    new_duration = max(new_duration, 0.02)
                    scale_desc = "extremely compressed into a needle"
                else:
                    # 策略 B：极端膨胀（占空比极高）
                    # 不管原来多宽，强制让它占满整个周期的 70% 到 90%
                    new_duration = random.uniform(0.7, 0.9)
                    
                    # 【防撞墙设计】：为了防止新宽度超出周期边界（1.0）被截断
                    # 我们强行把它的起始位置（start）往前移，让它能完整地“躺”在这个周期里
                    anomaly_params_dict['start'] = random.uniform(0.0, 1.0 - new_duration)
                    scale_desc = "extremely expanded into a massive block"

                anomaly_params_dict['duration'] = new_duration

                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                anomaly_details = f"季节性脉冲宽度异常，动态{scale_desc}，新持续时间为{new_duration:.2f}，强力打破占空比"

            elif anomaly_type == "family_change" and wave_type == 'wavelet':
                # 【核心改造 1】：划清界限，定义“平滑派”和“刺头派”
                sharp_families = ['haar', 'db2', 'sym2']
                smooth_families = ['db4', 'sym5', 'coif1', 'coif3', 'bior1.3', 'dmey']
                
                # 【核心改造 2】：不要同化所有人！随机挑选“一个”组件作为突变目标
                target_comp = random.choice(anomaly_params_dict['wavelet_components'])
                old_family = target_comp['family']
                
                # 【核心改造 3】：强制跨界突变，制造不可忽视的形态反差
                if old_family in sharp_families:
                    new_family = random.choice(smooth_families)
                else:
                    new_family = random.choice(sharp_families)
                    
                # 只改变这一个目标组件的家族属性
                target_comp['family'] = new_family
                
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                anomaly_details = f"季节性小波族异常，有意将一个'{old_family}'分量突变为对比鲜明的'{new_family}'，在不破坏整体频率复杂性的情况下创建结构不协和"

            elif anomaly_type == "scale_change" and wave_type == 'wavelet':
                # 【核心改造 1】：在循环外部定义“唯一的”全局尺度缩放因子
                # < 1: 所有小波变瘦（高频化）；> 1: 所有小波变胖（低频化）
                global_scale = rand_union(0.5, 0.8, 1.4, 2.0)
                
                # 【核心改造 2】：将同一个缩放比例平等地施加给所有组件，完美保留波的相对形态
                for comp in anomaly_params_dict['wavelet_components']:
                    for wp in comp['wavelets']:
                        wp['s'] *= global_scale
                        
                # 按照新的参数生成畸变后的波形
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 【核心改造 3】：抹平断崖 (Cross-fading 交叉渐变)
                # 强制缝合畸变波形与正常波形的边界
                fade_len = max(int(segment_length * 0.1), 3)
                if segment_length > fade_len * 2:
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    
                    # 左边界：原来的波形平滑退场，畸变的波形平滑进场
                    anomaly_wave[:fade_len] = (normal_wave[start : start + fade_len] * fade_out) + \
                                              (anomaly_wave[:fade_len] * fade_in)
                    # 右边界：畸变的波形平滑退场，让位给原有的波形
                    anomaly_wave[-fade_len:] = (normal_wave[end - fade_len : end] * fade_in) + \
                                               (anomaly_wave[-fade_len:] * fade_out)
                                               
                # 记录具体的畸变方向，方便排查
                scale_desc = "compressed (thinner/higher-freq)" if global_scale < 1 else "stretched (fatter/lower-freq)"
                anomaly_details = f"季节性小波尺度异常，全局均匀{scale_desc}，缩放因子为{global_scale:.2f}，边界交叉淡入淡出"

            elif anomaly_type == "shift_change" and wave_type == 'wavelet':
                # 【核心改造 1】：在循环外部定义统一的平移比例
                # 我们希望波形至少平移 20% 到 50% 的周期，以产生足够的视觉错位
                shift_fraction = random.uniform(0.2, 0.5)
                direction = random.choice([-1, 1])
                global_tau_shift = shift_fraction * period * direction
                
                # 【核心改造 2】：让所有小波组件“同进同退”，严格保持内部形态不散架
                for comp in anomaly_params_dict['wavelet_components']:
                    for wp in comp['wavelets']:
                        wp['tau'] = (wp['tau'] + global_tau_shift) % period
                        
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 【核心改造 3】：交叉渐变 (Cross-fading) 抹平边界断崖
                fade_len = max(int(segment_length * 0.1), 3)
                if segment_length > fade_len * 2:
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    
                    # 左侧缝合：原本的正常波形淡出，平移后的波形淡入
                    anomaly_wave[:fade_len] = (normal_wave[start : start + fade_len] * fade_out) + \
                                              (anomaly_wave[:fade_len] * fade_in)
                    # 右侧缝合：平移后的波形淡出，未来的正常波形淡入
                    anomaly_wave[-fade_len:] = (normal_wave[end - fade_len : end] * fade_in) + \
                                               (anomaly_wave[-fade_len:] * fade_out)
                                               
                anomaly_details = f"严格结构保持的小波移位异常，全局偏移所有分量的tau值{shift_fraction:.2f}个周期，边界交叉淡入淡出"

            elif anomaly_type == "amplitude_change" and wave_type == 'wavelet':
                # 【核心改造 1】：在循环外部，提前决定全局的缩放比例
                # 去掉了过于极端的 3.0，保持在合理的工业波动范围内
                global_scale = rand_union(0.3, 0.7, 1.3, 2.5)
                
                # 【核心改造 2】：将同一个 scale 应用于所有子组件，保持波的形态不被撕裂
                for comp in anomaly_params_dict['wavelet_components']:
                    for wp in comp['wavelets']:
                        wp['A'] *= global_scale
                        
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                # 记录具体的缩放比例，方便后续排查
                scale_type = "amplified" if global_scale > 1 else "attenuated"
                anomaly_details = f"季节性小波振幅异常，全局均匀{scale_type}，缩放因子为{global_scale:.2f}，保持波形形态"

            elif anomaly_type == "add_wavelet" and wave_type == 'wavelet':
                # 1. 强制选择“形状突兀、不连续”的基函数来制造形态破坏
                # haar 呈阶梯状，db2/sym2 也相对尖锐，加入平滑曲线中会非常扎眼
                sharp_families = ['haar', 'db2', 'sym2']
                
                # 尽量选一个当前序列里没有用过的刺头家族
                current_families = [comp['family'] for comp in anomaly_params_dict['wavelet_components']]
                available_sharp = [f for f in sharp_families if f not in current_families]
                new_family = random.choice(available_sharp if available_sharp else sharp_families)
                
                # 2. 制造频率（尺度 s）和振幅（A）的巨大反差
                new_wavelets = []
                # 随机加入 1 到 2 个高能突刺
                num_new_wavelets = random.randint(1, 2) 
                
                for _ in range(num_new_wavelets):
                    new_wavelets.append({
                        # 将尺度 s 压到极小（period/20 到 period/10），产生高频扭曲
                        's': random.uniform(period / 20, period / 10),
                        # 随机选一个发生的位置
                        'tau': random.uniform(0, period),
                        # 大幅拉升振幅，确保它能撕裂当前的波形轨迹
                        'A': random.uniform(3.0, 5.0) 
                    })
                    
                anomaly_params_dict['wavelet_components'].append({'family': new_family, 'wavelets': new_wavelets})
                
                anomaly_wave, _ = generate_seasonal_wave(
                    period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                )
                
                anomaly_details = f"季节性小波添加异常，注入{num_new_wavelets}个高能{new_family}小波，创建剧烈的结构扭曲"

            elif anomaly_type == "remove_wavelet" and wave_type == 'wavelet':
                num_components = len(anomaly_params_dict['wavelet_components'])
                
                # 【防投毒机制】：如果只有一个组件，绝对不能直接用 normal_wave 充当异常！
                # 这种情况下，我们强制把它变成一个极端的振幅衰减异常，确保异常确实存在
                if num_components <= 1:
                    anomaly_wave = normal_wave[start:end] * random.uniform(0.1, 0.3)
                    anomaly_details = "Forced amplitude drop as substitute for wavelet removal (only 1 component existed)"
                else:
                    # 【随机难度机制】：不要总是删最大的！
                    # 我们计算所有组件的能量，但从中随机挑选一个进行删除。
                    # 为了保证效果，我们给高能量组件更高的被选中概率。
                    energies = []
                    for comp in anomaly_params_dict['wavelet_components']:
                        energy = sum(w['A'] / np.sqrt(w['s']) for w in comp['wavelets'])
                        energies.append(energy)
                    
                    # 将能量转化为被选中的概率权重 (能量越大，越容易被删，但小能量也有机会)
                    total_energy = sum(energies)
                    probabilities = [e / total_energy for e in energies]
                    
                    # 按权重随机选择一个要删除的组件下标
                    remove_idx = random.choices(range(num_components), weights=probabilities, k=1)[0]
                    
                    removed_family = anomaly_params_dict['wavelet_components'][remove_idx]['family']
                    del anomaly_params_dict['wavelet_components'][remove_idx]
                    
                    anomaly_wave, _ = generate_seasonal_wave(
                        period, [cur_amp], [0, segment_length], segment_length, wave_type, anomaly_params_dict
                    )
                    anomaly_details = f"季节性小波移除异常，概率性地移除了'{removed_family}'分量，用于测试结构感知能力"

            elif anomaly_type == "waveform_inversion":
                # 第一步：计算出基础的倒影波形
                inverted_wave = -normal_wave[start:end]
                anomaly_wave = inverted_wave.copy()
                
                # 第二步：消除断崖，进行首尾交叉渐变缝合 (Cross-fading)
                fade_len = max(int(segment_length * 0.1), 3)
                if segment_length > fade_len * 2:
                    fade_in = np.linspace(0.0, 1.0, fade_len)
                    fade_out = np.linspace(1.0, 0.0, fade_len)
                    
                    # 左边界：原本的正向波形平滑退场，反转的负向波形平滑进场
                    anomaly_wave[:fade_len] = (normal_wave[start : start + fade_len] * fade_out) + \
                                              (inverted_wave[:fade_len] * fade_in)
                                              
                    # 右边界：反转的负向波形平滑退场，正向波形平滑回归
                    anomaly_wave[-fade_len:] = (normal_wave[end - fade_len : end] * fade_in) + \
                                               (inverted_wave[-fade_len:] * fade_out)
                                               
                anomaly_details = "A seasonal waveform inversion anomaly, smoothly cross-faded into an inverted waveform to prevent vertical boundary cliffs"

            elif anomaly_type == "amplitude_scaling":
                scale_factor = rand_union(0.5, 0.8, 1.4, 2.0)
                
                # 第一步：剥离局部基线（均值）
                # 我们只对波动的部分进行缩放，不改变波浪的绝对高度
                segment_wave = normal_wave[start:end]
                local_mean = np.mean(segment_wave)
                fluctuation = segment_wave - local_mean
                
                # 第二步：打造“平滑过渡遮罩（Tapering Mask）”
                segment_len = end - start
                # 取整个异常段的 10% 作为左右的渐变过渡区，避免断崖
                transition_len = max(int(segment_len * 0.1), 3) 
                
                # 初始化一个全屏都是目标缩放因子的遮罩
                mask = np.full(segment_len, scale_factor)
                
                # 只有当异常段足够长时，才应用淡入淡出
                if segment_len > transition_len * 2:
                    # 左边缘淡入：从 1.0（原本的大小）平滑爬升/下降到 scale_factor
                    mask[:transition_len] = np.linspace(1.0, scale_factor, transition_len)
                    # 右边缘淡出：从 scale_factor 平滑恢复回 1.0
                    mask[-transition_len:] = np.linspace(scale_factor, 1.0, transition_len)
                
                # 第三步：将波动部分乘以遮罩，然后再加回基线
                anomaly_wave = local_mean + (fluctuation * mask)
                
                anomaly_details = f"季节性振幅缩放异常，纯粹缩放波动{scale_factor:.2f}倍，平滑过渡以防止边界断崖"
            
            elif anomaly_type == "noise_injection":
                # 【核心改造 1】：压制真实信号 (Signal Attenuation)
                # 模拟传感器老化、接触不良或被遮挡，导致对真实物理量的捕捉能力急剧下降
                attenuation_factor = random.uniform(0.1, 0.3)
                attenuated_wave = normal_wave[start:end] * attenuation_factor
                
                # 【核心改造 2】：注入强破坏力的爆裂噪声 (Burst Noise)
                # 不是温和的 0.1~0.2 倍毛边，而是直接超越原本波浪振幅的巨大方差爆发
                noise_std = random.uniform(1.0, 2.5) * cur_amp
                burst_noise = np.random.normal(0, noise_std, segment_length)
                
                # 【核心改造 3】：可选的电磁干扰（EMI）共振串入
                # 真实传感器坏了经常会混入 50Hz/60Hz 的交流电底噪（表现为高频震荡）
                if random.random() > 0.5:
                    t = np.linspace(0, segment_length, segment_length)
                    high_freq_interference = np.sin(t * random.uniform(5.0, 10.0)) * (cur_amp * 0.5)
                    burst_noise += high_freq_interference
                
                # 合成：原本清晰的波浪消失了，变成了一团混乱的杂讯泥潭
                anomaly_wave = attenuated_wave + burst_noise
                
                anomaly_details = f"严重信噪比崩溃异常：真实信号衰减至{attenuation_factor:.2f}倍，被破坏性突发噪声淹没"

            # Apply anomaly to subinterval
            y_abnormal[anomaly_start_idx:anomaly_end_idx] = anomaly_wave[anomaly_start_idx - start:anomaly_end_idx - start]
            # Record anomaly details
            attribute_pool["seasonal_anomalies"].append({
                "type": anomaly_type,
                "start": anomaly_start_idx,
                "end": anomaly_end_idx,
                "indice": (k, len_),
                "details": anomaly_details
            })

        # Update seasonal description
        attribute_pool["seasonal"]['detail'] = f"时间序列呈现{attribute_pool['seasonal']['type']}："
        attribute_pool["seasonal"]["segments"] = []
        for i in range(len(amp)):
            segment_info = {
                "amplitude": round(amp[i], 2),
                "position_start": split_points[i],
                "position_end": split_points[i + 1],
                "description": f"振幅为{amp[i]:.1f}的周期性波动，从第{split_points[i]}点到第{split_points[i + 1]}点"
            }
            attribute_pool["seasonal"]["segments"].append(segment_info)
            attribute_pool["seasonal"]['detail'] += f"振幅为{amp[i]:.1f}的周期性波动，从第{split_points[i]}点到第{split_points[i + 1]}点，"
        attribute_pool["seasonal"]['detail'] = attribute_pool["seasonal"]['detail'][:-2] + "."
    else:
        attribute_pool["seasonal"]["segments"] = []
        attribute_pool["seasonal"]['detail'] = f"未观察到周期性波动，呈现{attribute_pool['seasonal']['type']}。"
    return y_normal, y_abnormal

def get_max_anomaly_length(anomaly_type: str, seq_len: int) -> int:
    """
    根据异常类型返回该类型的最大可能长度。
    
    Parameters:
    -----------
    anomaly_type : str
        异常类型名称
    seq_len : int
        序列总长度
    
    Returns:
    --------
    int
        该异常类型的最大可能长度
    """
    # 基于代码中各异常类型的实际长度计算
    length_config = {
        # 单点/短尖峰类 (长度固定或很短)
        "outlier": 1,
        "upward spike": 8,  # rise(3) + fall(3) + peak(2) 最大
        "downward spike": 8,
        
        # 连续尖峰类 (多个尖峰叠加)
        "continuous upward spike": 5 * 8 + 5 * 5,  # 5个尖峰 + 间隔
        "continuous downward spike": 5 * 8 + 5 * 5,
        
        # 宽尖峰类 (基于 seq_len 的比例)
        "wide upward spike": int(seq_len * 0.08) * 2 + 4,  # rise + fall + peak
        "wide downward spike": int(seq_len * 0.08) * 2 + 4,
        
        # 凸起类 (最长)
        "upward convex": int(seq_len * 0.2) + 10,  # convex_length + start/end
        "downward convex": int(seq_len * 0.2) + 10,
        
        # 震荡类
        "shake": int(seq_len * 0.15),
        
        # 持续性变化类 (影响到序列末尾，但异常区间本身较短)
        "sudden increase": 20,  # drop_length + recover_length
        "sudden decrease": 20,
        
        # 组合变化类
        "rapid rise followed by slow decline": int(seq_len * 0.15) + 5,
        "slow rise followed by rapid decline": int(seq_len * 0.15) + 5,
        "rapid decline followed by slow rise": int(seq_len * 0.15) + 5,
        "slow decline followed by rapid rise": int(seq_len * 0.15) + 5,
        
        # 尖峰后变化类
        "decrease after upward spike": 8 + int(seq_len * 0.05),
        "increase after downward spike": 8 + int(seq_len * 0.05),
        "increase after upward spike": 8 + int(seq_len * 0.05),
        "decrease after downward spike": 8 + int(seq_len * 0.05),
    }
    
    # 默认保守估计
    return length_config.get(anomaly_type, int(seq_len * 0.2))


def generate_local_chars(attribute_pool, overall_amplitude, seq_len, contrast=True, is_multi=False):
    """
    Generate a time series with local characteristics based on the given attribute pool.
    Parameters:
    attribute_pool (dict): A dictionary containing local characteristics to be applied to the time series.
                           Each local characteristic should have a "type", "position_start", and "amplitude".
    overall_amplitude (float): The overall amplitude to scale the local characteristics.
    seq_len (int): The length of the time series to be generated.
    Returns:
    tuple: (y_normal, y_abnormal) where y_normal is the normal time series and y_abnormal is the time series with anomalies.
    """
    x = np.arange(seq_len)
    y_normal = np.zeros(seq_len)
    y_abnormal = np.zeros(seq_len)
    level_shifts = []  # 用于记录持续性变化的水平移位事件

    # 应用局部特征
    for local_char in attribute_pool["local"]:
        local_position = local_char["position_start"]
        
        # 1. Determine Base Scale (Priority: Seasonal > Trend > Overall)
        if 'amplitude' in attribute_pool['seasonal'] and attribute_pool['seasonal']['amplitude'] != 0.0:
            base_scale = attribute_pool['seasonal']['amplitude']
        elif 'amplitude' in attribute_pool['trend'] and attribute_pool['trend']['amplitude'] != 0.0:
            base_scale = attribute_pool['trend']['amplitude']
        else:
            base_scale = overall_amplitude

        # 2. Determine Local Amplitude
        local_amplitude = local_char.get("amplitude")

        if local_amplitude is None:
            # Calculate based on anomaly type groups
            anomaly_type = local_char["type"]
            
            if anomaly_type == "outlier":
                if random.random() < 0.05:
                    multiplier = random.uniform(10.0, 20.0)
                else:
                    multiplier = 1.0 + np.random.exponential(scale=2.0)
            elif anomaly_type in ["upward spike", "downward spike", "continuous upward spike", "continuous downward spike", "wide upward spike", "wide downward spike"]:
                multiplier = 0.5 + np.random.exponential(scale=1.0)
            else:
                multiplier = 0.3 + np.random.exponential(scale=0.3)
            
            local_amplitude = multiplier * base_scale
            local_amplitude = np.abs(random.normalvariate(local_amplitude, local_amplitude / 5))

        # 3. SNR Guarantee: Ensure anomaly is visible above noise floor
        noise_std_est = 0.0
        if "noise" in attribute_pool:
            if "std" in attribute_pool["noise"]:
                noise_std_est = attribute_pool["noise"]["std"]
            else:
                # Estimate noise std based on noise type (reference: 5 * base_scale)
                noise_scale_ref = 5.0 * base_scale
                
                noise_type = attribute_pool["noise"].get("type", "low noise")
                if noise_type == "almost no noise":
                    noise_std_est =  0.003 * noise_scale_ref
                elif noise_type == "low noise":
                    noise_std_est = 0.01 * noise_scale_ref
                elif noise_type == "moderate noise":
                    noise_std_est = 0.02 * noise_scale_ref * 3.0
                elif noise_type == "high noise":
                    noise_std_est = 0.03 * noise_scale_ref * 5.0
        
        # Apply minimum amplitude threshold (K * noise_std)
        high_visibility_types = ["outlier", "upward spike", "downward spike", "continuous upward spike", "continuous downward spike", "wide upward spike", "wide downward spike"]
        sigma_multiplier = 6.0 if local_char["type"] in high_visibility_types else 3.0
        min_amplitude = sigma_multiplier * noise_std_est

        if local_amplitude < min_amplitude:
            local_amplitude = min_amplitude

        # 4. Multivariate Scaling
        if is_multi:
            local_amplitude *= 2

        if local_position is None:
            # 动态计算位置上限，根据异常类型的最大长度确定
            max_anomaly_len = get_max_anomaly_length(local_char["type"], seq_len)
            position_upper_bound = max(1, seq_len - max_anomaly_len)
            
            # 动态调整最小间距：如果异常数量多，则允许间距更小
            num_anomalies = len(attribute_pool['local'])
            if num_anomalies <= 5:
                min_dist = seq_len / 10.0
            else:
                min_dist = max(max_anomaly_len * 1.2, seq_len // 100)
            
            while True:
                local_position = random.randint(1, position_upper_bound)
                if all([abs(local_position - i['position_start']) > min_dist for i in attribute_pool['local'] if i['position_start'] is not None]):
                    local_char['position_start'] = local_position
                    break

        # 处理 "shake" 类型（非持续性）
        if local_char["type"] == "shake":
            peak_start = local_position
            peak_length = random.randint(10, int(seq_len * 0.15))
            peak_end = min(seq_len, peak_start + peak_length)
            actual_length = peak_end - peak_start
            
            # 1. 动态获取局部上下文的真实波动程度（复用我们之前提到的局部方差思路）
            # 为了防止原序列局部太过于平滑导致算出来的 std 为 0，给个基于整体的保底值
            local_std = np.std(y_normal[max(0, peak_start-20):peak_start]) + 1e-5
            base_noise_est = overall_amplitude * 0.05
            effective_std = max(local_std, base_noise_est)
            
            # 2. 制造真正的"震荡"：让局部的噪声方差急剧放大 5 到 12 倍
            volatility_multiplier = random.uniform(5.0, 12.0)
            shake_amplitude = effective_std * volatility_multiplier
            
            # 3. 两种真实的震荡形态：
            if random.random() > 0.5:
                # 模式A：机械高频震动 (高频正弦叠加极速衰减/包络)
                freq = random.uniform(20.0, 50.0) # 极高频
                envelope = np.hanning(actual_length) # 给震荡加一个汉宁窗，让它有"渐起-高潮-渐弱"的真实物理感
                shake_wave = np.sin(np.linspace(0, freq, actual_length)) * shake_amplitude * envelope
            else:
                # 模式B：宽频湍流/市场剧烈波动 (放大的随机游走或高斯噪声)
                shake_wave = np.random.normal(0, shake_amplitude, actual_length)
                # 可选：对随机噪声做个平滑，让它看起来像真实的物理湍流而不是白噪声
                shake_wave = np.convolve(shake_wave, np.ones(3)/3, mode='same')
                
            # 4. 叠加到异常序列上
            y_abnormal[peak_start:peak_end] += shake_wave
            
            local_char["position_end"] = peak_end
            local_char["detail"] = f"真实抖动（波动性爆发）异常，局部方差放大{volatility_multiplier:.1f}倍"

        # 处理 "upward spike" 类型（非持续性）
        elif local_char["type"] == "upward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 1.0
            peak_start = local_position
            spike = generate_spike(local_amplitude)
            peak_length = len(spike)
            y_abnormal[peak_start:peak_start + peak_length] += spike
            local_char["position_end"] = peak_start + peak_length
            local_char["detail"] = f"局部向上尖峰异常，急剧上升至振幅{local_amplitude:.2f}"

        # 处理 "downward spike" 类型（非持续性）
        elif local_char["type"] == "downward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 1.0
            peak_start = local_position
            spike = generate_spike(-local_amplitude)
            peak_length = len(spike)
            y_abnormal[peak_start:peak_start + peak_length] += spike
            local_char["position_end"] = peak_start + peak_length
            local_char["detail"] = f"局部向下尖峰异常，急剧下降至振幅{local_amplitude:.2f}"

        # 处理 "continuous upward spike" 类型（非持续性）
        elif local_char["type"] == "continuous upward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 0.8
            peak_region_start = local_position
            num_peaks = random.randint(2, 5)
            peaks = []
            all_amplitudes = []
            for _ in range(num_peaks):
                peak_start = random.randint(peak_region_start + 0, peak_region_start + 5)
                cur_amplitude = random.uniform(local_amplitude * 0.6, local_amplitude * 1.5)
                all_amplitudes.append(cur_amplitude)
                peaks.append(f"point {peak_start}")
                spike = generate_spike(cur_amplitude)
                peak_length = len(spike)
                y_abnormal[peak_start:peak_start + peak_length] += spike
                peak_region_start = peak_start + peak_length
            local_char["position_end"] = peak_start + peak_length
            local_amplitude = float(np.mean(all_amplitudes))
            local_char["detail"] = f"局部连续向上尖峰异常，包含{num_peaks}个连续尖峰，振幅范围从{min(all_amplitudes):.2f}到{max(all_amplitudes):.2f}"

        # 处理 "continuous downward spike" 类型（非持续性）
        elif local_char["type"] == "continuous downward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 0.8
            peak_region_start = local_position
            num_peaks = random.randint(2, 5)
            peaks = []
            all_amplitudes = []
            for _ in range(num_peaks):
                peak_start = random.randint(peak_region_start + 0, peak_region_start + 5)
                cur_amplitude = random.uniform(local_amplitude * 0.6, local_amplitude * 1.5)
                all_amplitudes.append(cur_amplitude)
                peaks.append(f"point {peak_start}")
                spike = generate_spike(-cur_amplitude)
                peak_length = len(spike)
                y_abnormal[peak_start:peak_start + peak_length] += spike
                peak_region_start = peak_start + peak_length
            local_char["position_end"] = peak_start + peak_length
            local_amplitude = float(np.mean(all_amplitudes))
            local_char["detail"] = f"局部连续向下尖峰异常，包含{num_peaks}个连续尖峰，振幅范围从{min(all_amplitudes):.2f}到{max(all_amplitudes):.2f}"

        # 处理 "upward convex" 类型（非持续性）
        elif local_char["type"] == "upward convex":
            # 1. 动态获取局部上下文，计算真实的背景波动程度
            window_size = 30
            start_idx = max(0, local_position - window_size)
            end_idx = min(seq_len, local_position + window_size)
            local_std = np.std(y_abnormal[start_idx:end_idx]) + 1e-5
            
            # 2. 摒弃全局振幅，让山丘的高度成为局部波动的 3 到 6 倍
            height = np.random.uniform(3.0, 6.0) * local_std
            
            # 3. 确定山丘的总底座长度 (占全长的 3% 到 10%)
            convex_length = random.randint(int(seq_len * 0.03), int(seq_len * 0.1))
            convex_start = local_position
            convex_end = min(seq_len, convex_start + convex_length)
            actual_length = convex_end - convex_start
            
            if actual_length > 5:
                # 4. 核心数学重构：利用余弦函数生成平滑的倒 U 型抛物曲线
                # t 从 0 走到 2π
                t = np.linspace(0, 2 * np.pi, actual_length)
                # (1 - cos(t)) 的范围是 0 到 2，乘以 height/2 后，恰好是从 0 到 height 再到 0
                convex_curve = (1 - np.cos(t)) * (height / 2)
                
                # 5. 将完美的山丘曲线叠加到原序列上，天衣无缝
                y_abnormal[convex_start:convex_end] += convex_curve
                
                # 6. 可选：在山丘顶部注入极微量的局部阻尼噪声，增加物理真实感
                if random.random() > 0.5:
                    noise = np.random.normal(0, local_std * 0.2, actual_length)
                    # 利用半波正弦遮罩，确保噪声集中在山顶，边缘依然保持绝对平滑
                    noise_mask = np.sin(t / 2) 
                    y_abnormal[convex_start:convex_end] += noise * noise_mask

            local_char["position_end"] = convex_end
            local_char["detail"] = f"真实向上凸起异常，由反余弦曲线塑造，平滑达到动态高度{height:.2f}"

        # 处理 "downward convex" 类型（非持续性）
        elif local_char["type"] == "downward convex":
            # 1. 动态获取局部上下文，决定坑的深度
            window_size = 30
            start_idx = max(0, local_position - window_size)
            end_idx = min(seq_len, local_position + window_size)
            local_std = np.std(y_abnormal[start_idx:end_idx]) + 1e-5
            
            # 坑的深度为局部波动的 3 到 6 倍
            depth = np.random.uniform(3.0, 6.0) * local_std
            
            # 2. 确定凹陷的总长度 (占全长的 3% 到 10%)
            convex_length = random.randint(int(seq_len * 0.03), int(seq_len * 0.1))
            convex_start = local_position
            convex_end = min(seq_len, convex_start + convex_length)
            actual_length = convex_end - convex_start
            
            if actual_length > 5:
                # 3. 核心数学重构：利用余弦函数生成平滑的 U 型抛物曲线
                # t 从 0 走到 2π，cos(t) 从 1 走到 -1 再回到 1
                # 我们稍作变换，生成一个两端为 0，中间为 -depth 的平滑下凹曲线
                t = np.linspace(0, 2 * np.pi, actual_length)
                # convex_curve 的范围是 0 到 -depth
                convex_curve = (np.cos(t) - 1) * (depth / 2)
                
                # 4. 将完美的 U 型曲线叠加到原序列上
                y_abnormal[convex_start:convex_end] += convex_curve
                
                # 5. 可选：在坑底注入极微量的局部形态噪声，增加真实感（而不是失控的全局正弦波）
                if random.random() > 0.5:
                    noise = np.random.normal(0, local_std * 0.2, actual_length)
                    # 利用半波正弦遮罩，确保噪声集中在坑底，边缘平滑过渡
                    noise_mask = np.sin(t / 2) 
                    y_abnormal[convex_start:convex_end] += noise * noise_mask

            local_char["position_end"] = convex_end
            local_char["detail"] = f"真实向下凹陷异常，由余弦半波塑造，平滑达到动态深度{-depth:.2f}"

        # 处理 "sudden increase" 类型（持续性）
        elif local_char["type"] == "sudden increase":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 2.0))) * overall_amplitude
            drop_length = random.randint(1, 10)
            y_abnormal[local_position:local_position + drop_length] += generate_ts_change(drop_length, local_amplitude)
            y_abnormal[local_position + drop_length:] += local_amplitude
            position_end = local_position + drop_length
            shift = local_amplitude
            if random.random() < 0.5:
                recover_length = random.randint(1, 10)
                recover_amplitude = random.uniform(0, local_amplitude / 3)
                y_abnormal[local_position + drop_length:local_position + drop_length + recover_length] += generate_ts_change(recover_length, -recover_amplitude)
                y_abnormal[local_position + drop_length + recover_length:] -= recover_amplitude
                position_end = local_position + drop_length + recover_length
                shift = local_amplitude - recover_amplitude
            local_char["position_end"] = position_end
            local_char["detail"] = f"局部突然增加异常，急剧上升{local_amplitude:.2f}"
            if 'recover_amplitude' in locals():
                local_char["detail"] += f"，随后部分下降{recover_amplitude:.2f}"
            level_shifts.append((position_end, shift))

        # 处理 "sudden decrease" 类型（持续性）
        elif local_char["type"] == "sudden decrease":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 2.0))) * overall_amplitude
            drop_length = random.randint(1, 10)
            y_abnormal[local_position:local_position + drop_length] += generate_ts_change(drop_length, -local_amplitude)
            y_abnormal[local_position + drop_length:] += -local_amplitude
            position_end = local_position + drop_length
            shift = -local_amplitude
            if random.random() < 0.5:
                recover_length = random.randint(1, 10)
                recover_amplitude = random.uniform(0, local_amplitude / 3)
                y_abnormal[local_position + drop_length:local_position + drop_length + recover_length] += generate_ts_change(recover_length, recover_amplitude)
                y_abnormal[local_position + drop_length + recover_length:] += recover_amplitude
                position_end = local_position + drop_length + recover_length
                shift = -local_amplitude + recover_amplitude
            local_char["position_end"] = position_end
            local_char["detail"] = f"局部突然减少异常，急剧下降{local_amplitude:.2f}"
            if 'recover_amplitude' in locals():
                local_char["detail"] += f"，随后部分上升{recover_amplitude:.2f}"
            level_shifts.append((position_end, shift))

        # 处理 "rapid rise followed by slow decline" 类型（非持续性）
        elif local_char["type"] == "rapid rise followed by slow decline":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 2.0))) * overall_amplitude
            rise_length = random.randint(1, 5)
            fall_length = random.randint(int(seq_len * 0.05), int(seq_len * 0.15))
            y_abnormal[local_position:local_position + rise_length] += generate_ts_change(rise_length, local_amplitude)
            y_abnormal[local_position + rise_length:local_position + rise_length + fall_length] += generate_ts_change(fall_length, -local_amplitude) + local_amplitude
            local_char["position_end"] = local_position + rise_length + fall_length
            local_char["detail"] = f"局部快速上升后缓慢下降异常，上升振幅为{local_amplitude:.2f}"

        # 处理 "slow rise followed by rapid decline" 类型（非持续性）
        elif local_char["type"] == "slow rise followed by rapid decline":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 2.0))) * overall_amplitude
            rise_length = random.randint(int(seq_len * 0.05), int(seq_len * 0.15))
            fall_length = random.randint(1, 5)
            y_abnormal[local_position:local_position + rise_length] += generate_ts_change(rise_length, local_amplitude)
            y_abnormal[local_position + rise_length:local_position + rise_length + fall_length] += generate_ts_change(fall_length, -local_amplitude) + local_amplitude
            local_char["position_end"] = local_position + rise_length + fall_length
            local_char["detail"] = f"局部缓慢上升后快速下降异常，上升振幅为{local_amplitude:.2f}"

        # 处理 "rapid decline followed by slow rise" 类型（非持续性）
        elif local_char["type"] == "rapid decline followed by slow rise":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 2.0))) * overall_amplitude
            drop_length = random.randint(1, 5)
            rise_length = random.randint(int(seq_len * 0.05), int(seq_len * 0.15))
            y_abnormal[local_position:local_position + drop_length] += generate_ts_change(drop_length, -local_amplitude)
            y_abnormal[local_position + drop_length:local_position + drop_length + rise_length] += generate_ts_change(rise_length, local_amplitude) - local_amplitude
            local_char["position_end"] = local_position + drop_length + rise_length
            local_char["detail"] = f"局部快速下降后缓慢上升异常，下降振幅为{local_amplitude:.2f}"

        # 处理 "slow decline followed by rapid rise" 类型（非持续性）
        elif local_char["type"] == "slow decline followed by rapid rise":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 2.0))) * overall_amplitude
            drop_length = random.randint(int(seq_len * 0.05), int(seq_len * 0.15))
            rise_length = random.randint(1, 5)
            y_abnormal[local_position:local_position + drop_length] += generate_ts_change(drop_length, -local_amplitude)
            y_abnormal[local_position + drop_length:local_position + drop_length + rise_length] += generate_ts_change(rise_length, local_amplitude) - local_amplitude
            local_char["position_end"] = local_position + drop_length + rise_length
            local_char["detail"] = f"局部缓慢下降后快速上升异常，下降振幅为{local_amplitude:.2f}"

        # 处理 "decrease after upward spike" 类型（持续性）
        elif local_char["type"] == "decrease after upward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            fall_amplitude = random.uniform(0.1, 0.7) * local_amplitude
            peak_start = local_position
            spike = generate_spike(local_amplitude)
            peak_length = len(spike)
            fall_length = random.randint(2, int(seq_len * 0.05))
            y_abnormal[peak_start:peak_start + peak_length] += spike
            y_abnormal[peak_start + peak_length:peak_start + peak_length + fall_length] += generate_ts_change(fall_length, -fall_amplitude)
            y_abnormal[peak_start + peak_length + fall_length:] -= fall_amplitude
            local_char["position_end"] = peak_start + peak_length + fall_length
            local_char["detail"] = f"局部向上尖峰后下降异常，尖峰振幅{local_amplitude:.2f}，随后下降{fall_amplitude:.2f}"
            level_shifts.append((peak_start + peak_length + fall_length, -fall_amplitude))

        # 处理 "increase after downward spike" 类型（持续性）
        elif local_char["type"] == "increase after downward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            fall_amplitude = random.uniform(0.1, 0.7) * local_amplitude
            peak_start = local_position
            spike = generate_spike(-local_amplitude)
            peak_length = len(spike)
            rise_length = random.randint(2, int(seq_len * 0.05))
            y_abnormal[peak_start:peak_start + peak_length] += spike
            y_abnormal[peak_start + peak_length:peak_start + peak_length + rise_length] += generate_ts_change(rise_length, fall_amplitude)
            y_abnormal[peak_start + peak_length + rise_length:] += fall_amplitude
            local_char["position_end"] = peak_start + peak_length + rise_length
            local_char["detail"] = f"局部向下尖峰后上升异常，尖峰振幅{local_amplitude:.2f}，随后上升{fall_amplitude:.2f}"
            level_shifts.append((peak_start + peak_length + rise_length, fall_amplitude))

        # --- 改造 1：向上尖峰后永久上升 (Increase after upward spike) ---
        elif local_char["type"] == "increase after upward spike":
            # 1. 动态获取局部方差，防止被淹没
            local_std = max(np.std(y_normal[max(0, local_position-20):local_position]), overall_amplitude * 0.05) + 1e-5
            
            # 2. 物理参数设计
            spike_amp = random.uniform(5.0, 10.0) * local_std         # 瞬间爆发的极高尖峰
            final_shift = random.uniform(0.3, 0.7) * spike_amp        # 无法完全恢复，永久停留在尖峰的 30%~70% 处
            
            rise_len = random.randint(1, 3)                           # 极速飙升
            fall_len = random.randint(2, 8)                           # 快速但不完全的回落
            
            # 3. 构建连续的相对增量 (避免跌回 0)
            spike_rise = generate_ts_change(rise_len, spike_amp, add_random_noise=False)
            # 翻转逻辑：从最高点 spike_amp，缓缓滑落到 final_shift，绝对不碰 0
            spike_fall = spike_amp - generate_ts_change(fall_len, spike_amp - final_shift, add_random_noise=False)
            
            # 4. 一次性注入连贯波形
            peak_start = local_position
            y_abnormal[peak_start : peak_start+rise_len] += spike_rise
            y_abnormal[peak_start+rise_len : peak_start+rise_len+fall_len] += spike_fall
            y_abnormal[peak_start+rise_len+fall_len:] += final_shift  # 永久移位
            
            local_char["position_end"] = peak_start + rise_len + fall_len
            local_char["detail"] = f"脉冲响应异常：向上尖峰至{spike_amp:.2f}，部分恢复至永久水平增加{final_shift:.2f}"
            level_shifts.append((peak_start + rise_len + fall_len, final_shift))


        # --- 改造 2：向下尖峰后永久下降 (Decrease after downward spike) ---
        elif local_char["type"] == "decrease after downward spike":
            local_std = max(np.std(y_normal[max(0, local_position-20):local_position]), overall_amplitude * 0.05) + 1e-5
            
            # 负向冲击
            spike_amp = -random.uniform(5.0, 10.0) * local_std        # 向下的深坑
            final_shift = random.uniform(0.3, 0.7) * spike_amp        # 永久停留在深坑的 30%~70% 处
            
            rise_len = random.randint(1, 3)
            fall_len = random.randint(2, 8)
            
            spike_rise = generate_ts_change(rise_len, spike_amp, add_random_noise=False)
            spike_fall = spike_amp - generate_ts_change(fall_len, spike_amp - final_shift, add_random_noise=False)
            
            peak_start = local_position
            y_abnormal[peak_start : peak_start+rise_len] += spike_rise
            y_abnormal[peak_start+rise_len : peak_start+rise_len+fall_len] += spike_fall
            y_abnormal[peak_start+rise_len+fall_len:] += final_shift
            
            local_char["position_end"] = peak_start + rise_len + fall_len
            local_char["detail"] = f"脉冲响应异常：向下尖峰至{spike_amp:.2f}，部分恢复至永久水平下降{final_shift:.2f}"
            level_shifts.append((peak_start + rise_len + fall_len, final_shift))

        # 处理 "wide upward spike" 类型（非持续性）
        elif local_char["type"] == "wide upward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 0.8
            rise_length = random.randint(int(seq_len * 0.02), min(int(seq_len * 0.08), 500))
            peak_length = random.randint(1, 4)
            fall_length = random.randint(int(seq_len * 0.02), min(int(seq_len * 0.08), 500))
            y_abnormal[local_position:local_position + rise_length] += generate_ts_change(rise_length, local_amplitude)
            y_abnormal[local_position + rise_length:local_position + rise_length + peak_length] += local_amplitude
            y_abnormal[local_position + rise_length + peak_length:local_position + rise_length + peak_length + fall_length] += generate_ts_change(fall_length, -local_amplitude) + local_amplitude
            local_char["position_end"] = local_position + rise_length + peak_length + fall_length
            local_char["detail"] = f"局部宽幅向上尖峰异常，振幅为{local_amplitude:.2f}"

        # 处理 "outlier" 类型（单点异常）
        elif local_char["type"] == "outlier":
            if local_amplitude is None:
                local_amplitude = (4.0 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 0.5
            direction = 1 if random.random() > 0.5 else -1
            y_abnormal[local_position] += direction * local_amplitude
            local_char["position_end"] = local_position + 1
            local_char["detail"] = f"单点离群值，{'正向' if direction > 0 else '负向'}振幅为{local_amplitude:.2f}"

        # 处理 "wide downward spike" 类型（非持续性）
        elif local_char["type"] == "wide downward spike":
            if local_amplitude is None:
                local_amplitude = (0.8 + np.abs(random.normalvariate(0.0, 6.0))) * overall_amplitude
            local_amplitude *= 0.8
            drop_length = random.randint(int(seq_len * 0.02), min(int(seq_len * 0.08), 500))
            peak_length = random.randint(1, 4)
            rise_length = random.randint(int(seq_len * 0.02), min(int(seq_len * 0.08), 500))
            y_abnormal[local_position:local_position + drop_length] += generate_ts_change(drop_length, -local_amplitude)
            y_abnormal[local_position + drop_length:local_position + drop_length + peak_length] -= local_amplitude
            y_abnormal[local_position + drop_length + peak_length:local_position + drop_length + peak_length + rise_length] += generate_ts_change(rise_length, local_amplitude) - local_amplitude
            local_char["position_end"] = local_position + drop_length + peak_length + rise_length
            local_char["detail"] = f"局部宽幅向下尖峰异常，振幅为{local_amplitude:.2f}"

        local_char['amplitude'] = local_amplitude

    if contrast == True:
        # 应用持续性水平移位到 y_normal
        for start_position, shift in sorted(level_shifts, key=lambda x: x[0]):
            if start_position < seq_len:  # 确保不超出序列长度
                y_normal[start_position:] += shift

        # 按位置排序局部特征
    attribute_pool["local"] = sorted(attribute_pool["local"], key=lambda x: x['position_start'])

    return y_normal, y_abnormal

def generate_trend(attribute_pool, y_normal, y_abnormal, overall_amplitude, overall_bias, seq_len):
    # Apply trend attribute
    trend = attribute_pool["trend"]["type"]

    if 'amplitude' in attribute_pool['trend']:
        amplitude = attribute_pool['trend']['amplitude']
    else:
        amplitude = random.uniform(0.8, 3.0) * overall_amplitude
    if 'start' in attribute_pool['trend']:
        bias = attribute_pool['trend']['start']
    else:
        bias = overall_bias

    if trend == "decrease":
        cur_value = generate_ts_change(seq_len, -amplitude, add_random_noise=False) + bias
        y_normal += cur_value
        y_abnormal += cur_value
        attribute_pool["trend"]["detail"] = f"从斜率角度来看，整体趋势呈下降趋势。"
        attribute_pool["trend"]["trend_list"] = [("decrease", 0, seq_len - 1)]
    elif trend == "increase":
        cur_value = generate_ts_change(seq_len, amplitude, add_random_noise=False) + bias
        y_normal += cur_value
        y_abnormal += cur_value
        attribute_pool["trend"]["detail"] = f"从斜率角度来看，整体趋势呈上升趋势。"
        attribute_pool["trend"]["trend_list"] = [("increase", 0, seq_len - 1)]
    elif trend == "multiple":
        # Ensure the generated trend has more than one type
        while True:
            points = generate_random_points(seq_len=seq_len)[0]
            if len(generate_trend_list(points, seq_len)) > 1:
                break
        trend_ts = generate_trend_curve(seq_len=seq_len, points=points)[1]
        y_normal += trend_ts * amplitude
        y_abnormal += trend_ts * amplitude
        attribute_pool["trend"]["detail"] = "从斜率角度来看，整体趋势包含多个不同段落：" + generate_trend_prompt(points)
        attribute_pool["trend"]["trend_list"] = generate_trend_list(points, seq_len)
    elif trend == "arima":
        arima_ts, arima_para = generate_arima_series(length=seq_len)
        if arima_para['d'] == 0:
            amplitude /= 2
        elif arima_para['d'] == 1:
            amplitude /= 1.5
        y_normal += arima_ts / (arima_ts.max() - arima_ts.min()) * amplitude 
        y_abnormal += arima_ts / (arima_ts.max() - arima_ts.min()) * amplitude 
        attribute_pool["trend"]["detail"] = "从斜率角度来看，整体趋势由ARIMA模型生成，参数为：" + str(arima_para)
        attribute_pool["trend"]["trend_list"] = [("arima", 0, seq_len - 1)]
    elif trend == "keep steady":
        y_normal += bias
        y_abnormal += bias
        attribute_pool["trend"]["detail"] = f"从斜率角度来看，整体趋势保持平稳。"
        attribute_pool["trend"]["trend_list"] = [("keep steady", 0, seq_len - 1)]

    # Find increase or decrease in local char
    local_phase_change = [i['type'] for i in attribute_pool["local"] if 'increase' in i['type'] or 'decrease' in i['type']]
    if len(local_phase_change):
        attribute_pool["trend"]["detail"] += f"然而，观察到局部相位变化，包括：{', '.join(local_phase_change)}。"
    attribute_pool["trend"]["start"] = round(float(y_normal[0]), 2)
    # attribute_pool["trend"]["amplitude"] = round(float(y_normal[-1] - y_normal[0]), 2)
    attribute_pool["trend"]["detail"] += (f"时间序列的值起始约为{float(y_normal[0]):.2f}，结束约为{float(y_normal[-1]):.2f}，"
                                          f"整体振幅为{float(y_normal[-1] - y_normal[0]):.2f}。")
    return y_normal, y_abnormal

def generate_split_points(seq_len: int, num_segments: int) -> list:
    if num_segments < 1:
        raise ValueError("Number of segments must be at least 1.")
    if seq_len < num_segments:
        raise ValueError("Sequence length must be at least equal to the number of segments.")

    min_segment_len = seq_len / num_segments / 2  # Minimum segment length
    split_points = [0]  # Start with the first point
    
    for _ in range(num_segments - 1):
        # Determine the valid range for the next split point
        min_point = split_points[-1] + min_segment_len
        max_point = seq_len - (num_segments - len(split_points)) * min_segment_len
        if min_point >= max_point:
            raise ValueError("Cannot generate split points satisfying the constraints.")
        
        # Randomly select a split point within the valid range
        split_points.append(int(random.uniform(min_point, max_point)))
    split_points.append(seq_len)
    
    return split_points

def generate_time_series(attribute_pool, seq_len=512, num_seasonal_anomalies=None, contrast=True, is_multi=False):
    """
    Generate a time series based on the given attribute pool and sequence length.
    Parameters:
    attribute_pool (dict): A dictionary containing attributes that define the characteristics of the time series.
    seq_len (int, optional): The length of the generated time series. Default is 512.
    Returns:
    tuple: A tuple containing the generated time series (numpy array) and the updated attribute pool (dict).
    The attribute_pool dictionary can contain the following keys:
    - "seasonal": A dictionary with a "type" key that defines the type of seasonal pattern.
    - "trend": A dictionary with a "type" key that defines the type of trend.
    - "frequency": A dictionary with "type" and "period" keys that define the frequency characteristics.
    - "overall_amplitude": A float that defines the overall amplitude of the time series.
    - "overall_bias": A float that defines the overall bias of the time series.
    - "local": A list of dictionaries that define local characteristics of the time series.
    - "statistics": A dictionary that will be populated with statistical information about the generated time series.
    The function performs the following steps:
    1. Adapts to legacy behavior by modifying the attribute pool based on certain conditions.
    2. Generates the base time series using a linear space.
    3. Adjusts the period based on the frequency attribute.
    4. Sets an overall amplitude and bias for the time series.
    5. Applies seasonal attributes to the time series.
    6. Applies local changes to the time series.
    7. Applies trend attributes to the time series.
    8. Replaces details in local characteristics with actual values from the time series.
    9. Adds noise to the time series.
    10. Adds statistical information to the attribute pool.
    Returns the generated time series and the updated attribute pool.
    """
    # Adapt to legacy behavior
    if not ENABLE_MULTIPLE_TREND:
        # (Step 1) Remove seasonal type
        if "no period" not in attribute_pool["seasonal"]['type']:
            attribute_pool["seasonal"]["type"] = "periodic fluctuation"

        # (Step 2) Remove multiple trend
        if attribute_pool["trend"]["type"] == "multiple":
            attribute_pool["trend"]["type"] = random.choice(["increase", "decrease", "keep steady"])

    # Generate timeseries
    x = np.linspace(0, 10 * np.pi, seq_len)
    y_normal = np.zeros_like(x)
    y_abnormal = np.zeros_like(x)

    period = seq_len
    if "frequency" in attribute_pool:
        # Respect explicitly provided period if present
        if "period" in attribute_pool["frequency"]:
            period = attribute_pool["frequency"]["period"]
        else:
            freq_type = attribute_pool["frequency"]['type']
            if freq_type == "high frequency":
                period = random.uniform(10.0, 30.0)
            elif freq_type == "moderate frequency":
                period = random.uniform(30.0, 100.0)
            elif freq_type == "low frequency":
                # Uniformly pick number of cycles in [4,20], derive period, clamp to [100, 1500]
                num_cycles = random.uniform(4.0, 20.0)
                period = seq_len / num_cycles
                if period < 100.0:
                    period = 100.0
                elif period > 1500.0:
                    period = 1500.0
            elif freq_type == "no periodicity":
                pass
            else:
                period = random.uniform(30.0, 100.0)

        if attribute_pool["frequency"]['type'] == "no periodicity":
            attribute_pool["frequency"]['period'] = 0.0
            attribute_pool["frequency"]['detail'] = "未观察到显著的周期性波动，整体几乎没有周期性。"
        else:
            attribute_pool["frequency"]['period'] = round(period, 1)
            attribute_pool["frequency"]['detail'] = f"每个波动周期约为{period:.1f}个点，因此整体波动为{attribute_pool['frequency']['type']}。"

    # Set an overall amplitude for all attributes (to ensure the time series is not too flat)
    if 'overall_amplitude' in attribute_pool and 'overall_bias' in attribute_pool:
        overall_amplitude = attribute_pool['overall_amplitude']
        overall_bias = attribute_pool['overall_bias']
    else:
        # Modified to match the scale of generate_attributes_from_set (0.1-10.0 for amp, -5.0-5.0 for bias)
        # Previous logic used powers of 10 which caused huge inconsistencies.
        overall_amplitude = random.uniform(0.1, 10.0)
        overall_bias = random.uniform(-5.0, 5.0)
        
        attribute_pool['overall_amplitude'] = overall_amplitude
        attribute_pool['overall_bias'] = overall_bias

    # Apply Seasonal Feature
    y_season_normal, y_season_anomaly = generate_seasonal(attribute_pool, overall_amplitude, seq_len, num_seasonal_anomalies)
    y_normal += y_season_normal
    y_abnormal += y_season_anomaly

    # Apply local changes
    y_local_normal, y_local_anomaly = generate_local_chars(attribute_pool, overall_amplitude, seq_len, contrast=contrast, is_multi=is_multi)
    y_normal += y_local_normal
    y_abnormal += y_local_anomaly

    # Apply trend attribute
    y_normal, y_abnormal = generate_trend(attribute_pool, y_normal, y_abnormal, overall_amplitude, overall_bias, seq_len)

    # Add optional periodic background spikes without affecting anomaly labels.
    y_for_noise = y_abnormal.copy()
    background_signal, background_metadata = generate_background_periodic_spikes(seq_len, overall_amplitude)
    attribute_pool["background_periodic_spike"] = background_metadata
    if background_metadata["enabled"]:
        y_normal += background_signal
        y_abnormal += background_signal

    # Add noise
    y_noise = generate_noise(attribute_pool, y_for_noise, overall_amplitude, seq_len)
    y_normal += y_noise
    y_abnormal += y_noise

    # Add statistic information to description
    attribute_pool["statistics"] = {
        "mean": round(float(np.mean(y_abnormal)), 2),
        "std": round(float(np.std(y_abnormal)), 2),
        "max": round(float(np.max(y_abnormal)), 2),
        "min": round(float(np.min(y_abnormal)), 2),
        "max_pos": int(np.argmax(y_abnormal)),
        "min_pos": int(np.argmin(y_abnormal))
    }

    return y_normal, y_abnormal, attribute_pool

def attribute_to_text(time_series: np.ndarray, attribute_pool: dict, generate_values: bool=True, include_attributes: List[str] = ['length', 'trend', 'periodicity', 'frequency', 'noise', 'local', 'statistic']) -> str:
    """
    Generates a textual description of a time series based on various attributes and attributes.
    Args:
        time_series (np.ndarray): The time series data as a numpy array.
        attribute_pool (dict): A dictionary containing attribute details for the time series.
        generate_values (bool, optional): Deprecated. Use 'statistic' in include_attributes instead. Defaults to True.
        include_attributes (List[str], optional): A list of attributes to include in the description. Defaults to ['length', 'trend', 'periodicity', 'frequency', 'noise', 'local', 'statistic'].
    Returns:
        str: A detailed textual description of the time series.
    """
    # Adapt to legacy parameters
    if not generate_values and 'statistic' in include_attributes:
        include_attributes.remove('statistic')
    elif generate_values and 'statistic' not in include_attributes:
        include_attributes.append('statistic')

    seq_len = len(time_series)
    segment_mean = [str(round(np.mean(time_series[i:i+seq_len//32]), 2)) for i in range(0, seq_len, seq_len // 32)]
    max_value = round(np.max(time_series), 2)
    min_value = round(np.min(time_series), 2)

    detailed_description = ''
    if 'length' in include_attributes:
        detailed_description += f"时间序列的长度为{seq_len}。"
    if 'trend' in include_attributes:
        detailed_description += f"{attribute_pool['trend']['detail']}"
    if 'periodicity' in include_attributes:
        detailed_description += attribute_pool['seasonal']['detail']
    if "no" not in attribute_pool['seasonal']['type'] and 'frequency' in include_attributes:
        detailed_description += attribute_pool['frequency']['detail']
    if 'noise' in include_attributes:
        detailed_description += attribute_pool['noise']['detail']
    if 'local' in include_attributes:
        if len(attribute_pool["local"]):
            detailed_description += '在局部特征方面，' + "；".join([f"{i['detail']}，形成{i['type']}" for i in attribute_pool['local']]) + '。'
        else:
            detailed_description += '未发现局部特征。'
    if 'statistic' in include_attributes:
        detailed_description += f"具体数据细节：时间序列被分为32段，每{seq_len // 32}个点的区间的近似均值分别为：{segment_mean}。整个序列的最大值为{max_value}，最小值为{min_value}。"
    if 'periodicity' in include_attributes:
        detailed_description += attribute_pool['seasonal']['detail']
        if "seasonal_anomalies" in attribute_pool and attribute_pool["seasonal_anomalies"]:
            for anomaly in attribute_pool["seasonal_anomalies"]:
                detailed_description += f"在第{anomaly['start']}点到第{anomaly['end']}点之间观察到异常{anomaly['type']}：{anomaly['details']}。"

    return detailed_description


def attribute_to_caption(time_series: np.ndarray, attribute_pool: dict, generate_values: bool=True) -> str:
    """
        Compared with text, caption is in a more natural and fluent way that combines the trend with the local flucations.
    """
    seq_len = len(time_series)
    segment_mean = [round(np.mean(time_series[i:i+seq_len//32]), 2) for i in range(0, seq_len, seq_len // 32)]
    max_value = round(np.max(time_series), 2)
    min_value = round(np.min(time_series), 2)

    # Some basic attribute_pool
    detailed_description = ''
    detailed_description += f"时间序列的长度为{seq_len}。"
    detailed_description += attribute_pool['seasonal']['detail']
    if "no" not in attribute_pool['seasonal']['type']:
        detailed_description += attribute_pool['frequency']['detail']
    detailed_description += attribute_pool['noise']['detail']

    # Combine the multiple attribute_pool
    detailed_description += "关于该时间序列的趋势和变化：在最开始，"
    all_local_changes = dict((int(v['position_start']), v) for v in attribute_pool['local'])
    cur_pos = 0
    while True:
        if cur_pos >= seq_len - 1:
            break

        # Find the next local change
        later_changes = sorted(k for k in all_local_changes if k >= cur_pos)
        later_trend = sorted(k[1] for k in attribute_pool["trend"]["trend_list"] if k[1] > cur_pos)
        cur_trend = [k for k in attribute_pool["trend"]["trend_list"] if (k[1] <= cur_pos < k[2])][0]

        if (len(later_changes) > 0 and len(later_trend) > 0 and later_changes[0] < later_trend[0]) or (len(later_changes) > 0 and len(later_trend) == 0):
            # Later is a change
            nxt_pos = later_changes[0]
            cur_change = [k for k in attribute_pool["local"] if k['position_start'] == nxt_pos][0]
            if nxt_pos > cur_pos:
                detailed_description += f"从第{cur_pos}点到第{nxt_pos}点，时间序列{cur_trend[0]}，数值从{float(time_series[cur_pos]):.2f}到{float(time_series[nxt_pos]):.2f}；"
            detailed_description += f"从第{cur_change['position_start']}点到第{cur_change['position_end']}点，{cur_change['detail']}，形成{cur_change['type']}；"
            cur_pos = cur_change['position_end']
        elif (len(later_changes) > 0 and len(later_trend) > 0 and later_changes[0] >= later_trend[0]) or (len(later_trend) > 0 and len(later_changes) == 0):
            # Later is a trend
            nxt_pos = later_trend[0]
            nxt_trend = [k for k in attribute_pool["trend"]["trend_list"] if k[1] == nxt_pos]
            if nxt_pos > cur_pos:
                detailed_description += f"从第{cur_pos}点到第{nxt_pos}点，时间序列{cur_trend[0]}，数值从{float(time_series[cur_pos]):.2f}到{float(time_series[nxt_pos]):.2f}，然后时间序列的趋势变为{nxt_trend[0][0]}；"
            cur_pos = nxt_pos
        else:
            # Later is the end
            nxt_pos = seq_len - 1
            if nxt_pos > cur_pos:
                detailed_description += f"最后，从第{cur_pos}点到第{nxt_pos}点，时间序列{cur_trend[0]}，数值从{float(time_series[cur_pos]):.2f}到{float(time_series[nxt_pos]):.2f}。"
            break
    
    if generate_values:
        detailed_description += f"具体数据细节：时间序列被分为32段，每{seq_len // 32}个点的区间的近似均值分别为：{segment_mean}。整个序列的最大值为{max_value}，最小值为{min_value}，起始值为{float(time_series[0]):.2f}，结束值为{float(time_series[-1]):.2f}。"
        
        # Random choose some points
        for _ in range(5):
            cur_pos = random.choice(list(range(seq_len)))
            detailed_description += f"第{cur_pos}点的值为{float(time_series[cur_pos]):.2f}。"

    return detailed_description

def prompt_to_inference(timeseries: np.ndarray, prompt: str) -> str:
    prompt_list = prompt.split("<ts><ts/>")
    result = prompt_list[0]

    for i in range(len(prompt_list) - 1):
        cur_ts = timeseries[i]
        if type(cur_ts) == np.ndarray:
            cur_ts = cur_ts.tolist()
        cur_ts = [[round(float(v), 4) for v in item] for item in cur_ts]
        result += f"<ts>{cur_ts}<ts/>" + prompt_list[i + 1]

    return result
