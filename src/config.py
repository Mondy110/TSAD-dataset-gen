"""
时间序列生成配置模块

本模块定义了用于生成合成时间序列数据的配置参数和属性集合。
支持多种周期性模式、趋势类型、噪声级别和异常模式的灵活配置。

使用方式:
    - use_attribute_set=True: 使用本模块的 ALL_ATTRIBUTE_SET 进行权重驱动的随机生成（推荐）
    - use_attribute_set=False: 使用 config/synthetic.json 中预定义的 metric 配置生成

作者: TSAD Dataset Generator
"""

import os

# ==============================================================================
# 路径配置
# ==============================================================================

# 默认配置文件路径，用于 use_attribute_set=False 时的 metric 配置
DEFAULT_CONFIG_PATH = 'config/synthetic.json'

# 可通过环境变量 CHATTS_CONFIG_PATH 覆盖默认配置路径
# 示例: export CHATTS_CONFIG_PATH='/path/to/custom_config.json'
CONFIG_PATH = os.getenv('CHATTS_CONFIG_PATH', DEFAULT_CONFIG_PATH)

# ==============================================================================
# 属性集配置
# ==============================================================================

# 季节性异常权重乘数
# 用于放大特定季节性异常类型的权重，使其更容易被选中
# 实际权重 = 基础权重 * SEASONAL_FREQUENCY_WEIGHT
SEASONAL_FREQUENCY_WEIGHT = 10

# 全局属性集合配置
# 当 use_attribute_set=True 时，时间序列的所有属性都从此配置中按权重随机采样
ALL_ATTRIBUTE_SET = {
    # =========================================================================
    # 整体时间序列特征配置
    # =========================================================================
    # 这些属性定义了时间序列的基本组成成分：周期性、趋势、频率、噪声
    # 数值代表选择概率（同一类别内概率之和应为1.0）
    "overall_attribute": {
        # ---------------------------------------------------------------------
        # 季节性/周期性模式配置
        # ---------------------------------------------------------------------
        # 定义时间序列的周期性波动类型
        # 数值: 选择概率，所有概率之和为1.0
        "seasonal": {
            "no periodic fluctuation": 0.2,      # 无周期性波动（纯趋势或纯噪声序列）
            "sin periodic fluctuation": 0.3,     # 正弦波周期性（最常见，适合模拟自然现象）
            "square periodic fluctuation": 0.1, # 方波周期性（适合模拟开关状态切换）
            "triangle periodic fluctuation": 0.1, # 三角波周期性（适合模拟线性变化过程）
            "wavelet periodic fluctuation": 0.3, # 小波周期性（复杂多频率成分，模拟真实信号）
        },

        # ---------------------------------------------------------------------
        # 趋势类型配置
        # ---------------------------------------------------------------------
        # 定义时间序列的整体变化方向
        # 数值: 选择概率，所有概率之和为1.0
        "trend": {
            "decrease": 0.2,      # 下降趋势
            "increase": 0.2,      # 上升趋势
            "keep steady": 0.2,   # 平稳（无明显趋势）
            "multiple": 0.2,      # 多段趋势（序列被分为多段，每段有不同的趋势方向）
            "arima": 0.2          # ARIMA模型生成（自回归积分滑动平均，自动生成趋势）
        },

        # ---------------------------------------------------------------------
        # 频率类型配置
        # ---------------------------------------------------------------------
        # 定义周期性波动的频率（仅当存在周期性时有效）
        # 数值: 选择概率，所有概率之和为1.0
        # 周期范围映射:
        #   - high frequency: 周期 10-30 个时间点
        #   - moderate frequency: 周期 30-100 个时间点
        #   - low frequency: 周期 100-1500 个时间点（或根据seq_len动态计算）
        "frequency": {
            "high frequency": 0.3,     # 高频（短周期，波动频繁）
            "moderate frequency": 0.3, # 中频（中等周期）
            "low frequency": 0.4       # 低频（长周期，波动稀疏）
        },

        # ---------------------------------------------------------------------
        # 噪声级别配置
        # ---------------------------------------------------------------------
        # 定义时间序列中叠加的随机噪声强度
        # 数值: 选择概率，所有概率之和为1.0
        # 注意: 当存在周期性波动时，系统会自动重新选择低噪声类型以保证周期性可见
        "noise": {
            "low noise": 0.25,        # 低噪声（轻微扰动）
            "moderate noise": 0.25,   # 中等噪声（适度扰动）
            "high noise": 0.25,       # 高噪声（强烈扰动）
            "almost no noise": 0.25,  # 几乎无噪声（纯净信号）
        }
    },

    # =========================================================================
    # 季节性异常类型配置
    # =========================================================================
    # 季节性异常是指在周期性模式上发生的全局性变化
    # 数值: 权重（非概率），数值越大越容易被选中
    # 分类:
    #   - common: 所有周期性类型通用的异常
    #   - sin/triangle/square/wavelet: 特定周期性类型的专属异常
    "seasonal_anomalies": {
        # ---------------------------------------------------------------------
        # 通用季节性异常（适用于所有周期性类型）
        # ---------------------------------------------------------------------
        "common": {
            "none": 10,                                    # 无季节性异常（正常状态）
            "waveform_inversion": 5 * SEASONAL_FREQUENCY_WEIGHT,   # 波形反转（上下翻转）
            "amplitude_scaling": 5 * SEASONAL_FREQUENCY_WEIGHT,    # 振幅缩放（振幅突变）
            "noise_injection": 5 * SEASONAL_FREQUENCY_WEIGHT,      # 噪声注入（周期内噪声突增）
            "frequency_change": 5 * SEASONAL_FREQUENCY_WEIGHT      # 频率变化（周期长度突变）
        },

        # ---------------------------------------------------------------------
        # 正弦波专属异常
        # ---------------------------------------------------------------------
        # 仅当 seasonal_type = "sin periodic fluctuation" 时可选择
        "sin": {
            "waveform_change": 5 * SEASONAL_FREQUENCY_WEIGHT,      # 波形变化（正弦波变形为其他波形）
            "phase_shift": 5 * SEASONAL_FREQUENCY_WEIGHT,          # 相位偏移（波形左右移动）
            "add_harmonic": 3 * SEASONAL_FREQUENCY_WEIGHT,         # 添加谐波（增加高频成分）
            "remove_harmonic": 3 * SEASONAL_FREQUENCY_WEIGHT,      # 移除谐波（减少高频成分）
            "modify_harmonic_phase": 3 * SEASONAL_FREQUENCY_WEIGHT,    # 修改谐波相位
            "modify_harmonic_amp_mod": 3 * SEASONAL_FREQUENCY_WEIGHT,  # 修改谐波振幅调制
            "modify_harmonic_mod_freq": 3 * SEASONAL_FREQUENCY_WEIGHT, # 修改谐波调制频率
            "modify_harmonic_mod_phase": 3 * SEASONAL_FREQUENCY_WEIGHT # 修改谐波调制相位
        },

        # ---------------------------------------------------------------------
        # 方波专属异常
        # ---------------------------------------------------------------------
        # 仅当 seasonal_type = "square periodic fluctuation" 时可选择
        "square": {
            "pulse_shift": 5 * SEASONAL_FREQUENCY_WEIGHT,          # 脉冲偏移（高低电平切换位置变化）
            "pulse_width_modulation": 5 * SEASONAL_FREQUENCY_WEIGHT # 脉宽调制（高低电平持续时间变化）
        },

        # ---------------------------------------------------------------------
        # 三角波专属异常
        # ---------------------------------------------------------------------
        # 仅当 seasonal_type = "triangle periodic fluctuation" 时可选择
        "triangle": {
            "pulse_shift": 5 * SEASONAL_FREQUENCY_WEIGHT,          # 脉冲偏移（峰值位置变化）
            "pulse_width_modulation": 5 * SEASONAL_FREQUENCY_WEIGHT # 脉宽调制（上升/下降斜率变化）
        },

        # ---------------------------------------------------------------------
        # 小波专属异常
        # ---------------------------------------------------------------------
        # 仅当 seasonal_type = "wavelet periodic fluctuation" 时可选择
        "wavelet": {
            "family_change": 5 * SEASONAL_FREQUENCY_WEIGHT,        # 小波族变化（如Morlet变MexicanHat）
            "scale_change": 5 * SEASONAL_FREQUENCY_WEIGHT,         # 尺度变化（小波宽度变化）
            "shift_change": 5 * SEASONAL_FREQUENCY_WEIGHT,         # 平移变化（小波位置变化）
            "amplitude_change": 5 * SEASONAL_FREQUENCY_WEIGHT,     # 振幅变化
            "add_wavelet": 3 * SEASONAL_FREQUENCY_WEIGHT,          # 添加小波成分
            "remove_wavelet": 3 * SEASONAL_FREQUENCY_WEIGHT        # 移除小波成分
        }
    },

    # =========================================================================
    # 局部/点异常类型配置
    # =========================================================================
    # 局部异常是指时间序列中特定位置发生的短暂变化
    # 每个样本可随机生成 0-3 个局部异常点
    # 数值: 权重（非概率），数值越大越容易被选中
    "change": {
        # 尖峰类异常
        "shake": 4,                    # 抖动（短时间内小幅波动）
        "upward spike": 12,            # 向上尖峰（瞬时突增，最常见的异常类型之一）
        "downward spike": 10,          # 向下尖峰（瞬时突降）
        "continuous upward spike": 4,  # 连续向上尖峰（多次递增尖峰）
        "continuous downward spike": 2, # 连续向下尖峰（多次递减尖峰）

        # 凸起类异常
        "upward convex": 2,            # 向上凸起（平滑的上升后下降）
        "downward convex": 2,          # 向下凹陷（平滑的下降后上升）

        # 突变类异常
        "sudden increase": 2,          # 突然增加（阶跃上升）
        "sudden decrease": 2,          # 突然减少（阶跃下降）

        # 渐变类异常（上升后下降或下降后上升）
        "rapid rise followed by slow decline": 2,   # 快升慢降
        "slow rise followed by rapid decline": 2,   # 慢升快降
        "rapid decline followed by slow rise": 2,   # 快降慢升
        "slow decline followed by rapid rise": 2,   # 慢降快升

        # 组合类异常（尖峰后的趋势变化）
        "decrease after upward spike": 3,   # 向上尖峰后下降
        "increase after downward spike": 3, # 向下尖峰后上升
        "increase after upward spike": 3,   # 向上尖峰后继续上升
        "decrease after downward spike": 3, # 向下尖峰后继续下降

        # 宽峰类异常
        "wide upward spike": 3,        # 宽向上尖峰（持续较长时间的上升脉冲）
        "wide downward spike": 3,      # 宽向下尖峰（持续较长时间的下降脉冲）

        # 离群点
        "outlier": 40                  # 离群点（单个极端值，权重最高，最常出现）
    }
}