import numpy as np
import matplotlib.pyplot as plt
import textwrap

from chatts.ts_generator_update import generate_controlled_attributes, generate_time_series
from check_anomaly import check_anomaly

template_controlled = {
    'seasonal': {
        # no periodic fluctuation
        # sin periodic fluctuation
        # square periodic fluctuation
        # triangle periodic fluctuation
        # wavelet periodic fluctuation
        'type': 'no periodic fluctuation', 
        # (5, 30)
        # 'amplitude': 17.529993013633906
        'amplitude': 0.0
    }, 
    'trend': {
        # decrease
        # increase
        # keep steady
        # multiple
        # arima
        'type': 'arima', 
        # (0, 1000)
        'start': 130.52283619809324, 
        # (0, 100)
        'amplitude': 34.4352445465347
    }, 
    'local': [
        # {
        #     'type': "shake"
        #             "upward spike"
        #             "downward spike"
        #             "continuous upward spike"
        #             "continuous downward spike"
        #             "upward convex"
        #             "downward convex"
        #             "sudden increase"
        #             "sudden decrease"
        #             "rapid rise followed by slow decline"
        #             "slow rise followed by rapid decline"
        #             "rapid decline followed by slow rise"
        #             "slow decline followed by rapid rise"
        #             "decrease after upward spike"
        #             "increase after downward spike"
        #             "increase after upward spike"
        #             "decrease after downward spike"
        #             "wide upward spike"
        #             "wide downward spike"
        #             "outlier"
        #     'position_start': None
        #     'amplitude': (0, 10)
        # }
        {
            'type': 'slow decline followed by rapid rise', 
            'position_start': None, 
            'amplitude': 5.144673539008404
        }, 
        {
            'type': 'sudden decrease', 
            'position_start': None, 
            'amplitude': 7.364374800286011
        },
        {
            'type': 'outlier', 
            'position_start': None, 
            'amplitude': 7.364374800286011
        }
    ], 
    'frequency': {
        # low frequency if period > 30 else high frequency
        'type': 'high frequency', 
        # (24, 200)
        'period': 25.0
    }, 
    'noise': {
        # "low noise"
        # "moderate noise"
        # "high noise"
        # "almost no noise"
        'type': 'almost no noise'
    },
    # ===== below is optional =====
    # 'seasonal_anomalies': [
    #     # can add only one element
    #     {
    #         # "common":
    #         #     "none" # refers to no anomaly
    #         #     "waveform_inversion"
    #         #     "amplitude_scaling"
    #         #     "noise_injection"
    #         #     "frequency_change"
    #         # "sin":
    #         #     "waveform_change"
    #         #     "phase_shift"
    #         #     "add_harmonic"
    #         #     "remove_harmonic"
    #         #     "modify_harmonic_phase"
    #         #     "modify_harmonic_amp_mod"
    #         #     "modify_harmonic_mod_freq"
    #         #     "modify_harmonic_mod_phase"
    #         # "square":
    #         #     "pulse_shift"
    #         #     "pulse_width_modulation"
    #         # "triangle":
    #         #     "pulse_shift"
    #         #     "pulse_width_modulation"
    #         # "wavelet":
    #         #     "family_change"
    #         #     "scale_change"
    #         #     "shift_change"
    #         #     "amplitude_change"
    #         #     "add_wavelet"
    #         #     "remove_wavelet"
    #         "type": "waveform_inversion"
    #     }
    # ],
    # 'overall_amplitude': 20,
    # 'overall_bias': 100
}


def vis(seq_len=1000):
    while True:
        normal_timeseries, timeseries, attribute_pool = generate_time_series(template_controlled, seq_len, contrast=False)
        if check_anomaly(timeseries, attribute_pool):
            break
    mean = np.mean(timeseries)
    scaled_normal_timeseries = normal_timeseries - mean
    scaled_timeseries = timeseries - mean
    scale_factor = 1.0
    if np.any(np.abs(scaled_timeseries) >= 3.0):
        scale_factor = np.max(np.abs(scaled_timeseries)) / 3.0
        scaled_timeseries /= scale_factor
        scaled_normal_timeseries /= scale_factor
    scaled_timeseries = scaled_timeseries.tolist()
    scaled_normal_timeseries = scaled_normal_timeseries.tolist()
    sample = check_anomaly(scaled_timeseries, attribute_pool)
    labels_ts = sample['labels']
    attribute = sample['attribute_type']
    anomalies = sample['anomalies']

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(20, 18), sharex=True)
    attr_str = ';  '.join([f"{k}: {v}" for k, v in attribute.items() if v])
    anomalies_str = ';  '.join([f"{k}: {v}" for k, v in anomalies.items()])
    wrap_width = 100
    wrapped_attrs = textwrap.fill(f"Attributes: {attr_str}", width=wrap_width)
    wrapped_anomalies = textwrap.fill(f"Anomalies: {anomalies_str}", width=wrap_width)
    title = f"Time Series Visualization\n{wrapped_attrs}\n{wrapped_anomalies}"    
    fig.suptitle(title, fontsize=22)
    
    time_steps = np.arange(len(timeseries))
    ax1.plot(time_steps, scaled_timeseries, label='Anomalous Timeseries', color='red', linewidth=1)
    ax1.plot(time_steps, scaled_normal_timeseries, label='Normal Timeseries', color='green', linewidth=1)
    ax1.set_title("Normal vs. Anomalous Time Series", fontsize=16)
    ax1.set_ylabel('Value', fontsize=14)
    ax1.legend(fontsize=14)
    ax1.grid(True)

    ax2.plot(time_steps, scaled_normal_timeseries, label='Normal Timeseries', color='green', linewidth=1)
    ylim2 = ax2.get_ylim()
    ax2.set_ylim(ylim2)
    ax2.set_title("Normal Time Series", fontsize=16)
    ax2.set_ylabel('Value', fontsize=14)
    ax2.legend(fontsize=14)
    ax2.grid(True)

    ax3.plot(time_steps, scaled_timeseries, label='Anomalous Timeseries', color='blue', linewidth=1)
    ylim3 = ax3.get_ylim()
    ax3.fill_between(time_steps, ylim3[0], ylim3[1], where=np.array(labels_ts) == 1, 
                     color='red', alpha=0.3, interpolate=False, label='Anomaly Region')
    ax3.set_ylim(ylim3)
    ax3.set_title(f"Anomalous Time Series with Shading", fontsize=16)
    ax3.set_xlabel('Time Step', fontsize=14)
    ax3.set_ylabel('Value', fontsize=14)
    ax3.legend(fontsize=14)
    ax3.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('data_generate/vis/vis_controlled.png')
    plt.close(fig)


if __name__ == "__main__":
    vis(500)