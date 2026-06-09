# 时序异常检测数据集生成器 - 完整指南

## 项目概述

这是一个用于生成合成时序异常检测数据集的 Python 工具，支持单变量和多变量时序数据生成，可灵活配置各种异常模式。

---

## 支持的时序类型

### 1. 单变量时序 (Univariate)

单一维度的时间序列数据，适用于基础异常检测任务。

### 2. 多变量时序 (Multivariate)

- 支持 2-50 个特征维度
- 基于 DAG (有向无环图) 的特征依赖关系
- 支持滞后相关性 (lag dependencies)
- 可应用激活函数

---

## 时序基础组件

### 季节性 (Seasonal)

| 类型 | 描述 |
|------|------|
| `no periodic fluctuation` | 无周期波动 |
| `sin periodic fluctuation` | 正弦波周期性波动 |
| `square periodic fluctuation` | 方波周期性波动 |
| `triangle periodic fluctuation` | 三角波周期性波动 |
| `wavelet periodic fluctuation` | 小波周期性波动 |

**小波族支持**: `db2`, `db4`, `sym2`, `sym5`, `coif1`, `coif3`, `haar`, `bior1.3`, `dmey`

### 趋势 (Trend)

| 类型 | 描述 |
|------|------|
| `decrease` | 下降趋势 |
| `increase` | 上升趋势 |
| `keep steady` | 保持平稳 |
| `multiple` | 多段趋势（启用 `ENABLE_MULTIPLE_TREND`）|
| `arima` | ARIMA 模型生成趋势 |

### 频率 (Frequency)

| 类型 | 周期范围 |
|------|----------|
| `high frequency` | 周期 < 30 |
| `moderate frequency` | 中等频率 |
| `low frequency` | 周期 >= 30 |

### 噪声 (Noise)

| 类型 | 描述 |
|------|------|
| `almost no noise` | 几乎无噪声 |
| `low noise` | 低噪声 |
| `moderate noise` | 中等噪声 |
| `high noise` | 高噪声 |

---

## 异常类型分类

### 一、局部异常 (Local Anomalies / Point Anomalies)

#### 1. 尖峰类 (Spikes)

| 异常名称 | 中文描述 | 特点 |
|----------|----------|------|
| `upward spike` | 向上尖峰 | 单点向上突变 |
| `downward spike` | 向下尖峰 | 单点向下突变 |
| `wide upward spike` | 宽向上尖峰 | 持续的向上尖峰区域 |
| `wide downward spike` | 宽向下尖峰 | 持续的向下尖峰区域 |
| `continuous upward spike` | 连续向上尖峰 | 多个连续向上的尖峰 |
| `continuous downward spike` | 连续向下尖峰 | 多个连续向下的尖峰 |

#### 2. 凸形类 (Convex)

| 异常名称 | 中文描述 |
|----------|----------|
| `upward convex` | 向上凸形 |
| `downward convex` | 向下凸形 |

#### 3. 突变类 (Sudden Changes)

| 异常名称 | 中文描述 |
|----------|----------|
| `sudden increase` | 突然增加 |
| `sudden decrease` | 突然减少 |

#### 4. 斜坡类 (Ramps)

| 异常名称 | 中文描述 |
|----------|----------|
| `rapid rise followed by slow decline` | 快速上升后缓慢下降 |
| `slow rise followed by rapid decline` | 缓慢上升后快速下降 |
| `rapid decline followed by slow rise` | 快速下降后缓慢上升 |
| `slow decline followed by rapid rise` | 缓慢下降后快速上升 |

#### 5. 组合变化类 (Composite)

| 异常名称 | 中文描述 |
|----------|----------|
| `decrease after upward spike` | 向上尖峰后下降 |
| `increase after downward spike` | 向下尖峰后上升 |
| `increase after upward spike` | 向上尖峰后继续上升 |
| `decrease after downward spike` | 向下尖峰后继续下降 |

#### 6. 其他

| 异常名称 | 中文描述 |
|----------|----------|
| `shake` | 抖动 |
| `outlier` | 离群点 |

---

### 二、季节性异常 (Seasonal Anomalies)

#### 通用季节性异常

| 异常名称 | 中文描述 | 适用波形 |
|----------|----------|----------|
| `waveform_inversion` | 波形反转 | 所有 |
| `amplitude_scaling` | 幅度缩放 | 所有 |
| `noise_injection` | 噪声注入 | 所有 |
| `frequency_change` | 频率变化 | 所有 |

#### 正弦波特定异常

| 异常名称 | 中文描述 |
|----------|----------|
| `waveform_change` | 波形变化 |
| `phase_shift` | 相位偏移 |
| `add_harmonic` | 添加谐波 |
| `remove_harmonic` | 移除谐波 |
| `modify_harmonic_phase` | 修改谐波相位 |
| `modify_harmonic_amp_mod` | 修改谐波幅度调制 |
| `modify_harmonic_mod_freq` | 修改谐波调制频率 |
| `modify_harmonic_mod_phase` | 修改谐波调制相位 |

#### 方波特定异常

| 异常名称 | 中文描述 |
|----------|----------|
| `pulse_shift` | 脉冲偏移 |
| `pulse_width_modulation` | 脉宽调制 |

#### 三角波特定异常

| 异常名称 | 中文描述 |
|----------|----------|
| `pulse_shift` | 脉冲偏移 |
| `pulse_width_modulation` | 脉宽调制 |

#### 小波特定异常

| 异常名称 | 中文描述 |
|----------|----------|
| `family_change` | 小波族变化 |
| `scale_change` | 尺度变化 |
| `shift_change` | 位移变化 |
| `amplitude_change` | 幅度变化 |
| `add_wavelet` | 添加小波 |
| `remove_wavelet` | 移除小波 |

---

### 三、背景异常 (Background Anomalies)

在时序背景中随机注入的异常模式：

#### 1. 周期性尖峰 (Periodic Spike)

```python
BACKGROUND_PERIODIC_SPIKE_PROB = 0.02  # 发生概率
```

- 在背景中定期出现的尖峰
- 可配置周期、宽度、幅度
- 支持抖动 (jitter)

#### 2. 周期性噪声调制 (Periodic Noise Modulation)

```python
BACKGROUND_PERIODIC_NOISE_MODULATION_PROB = 0.10
```

- 噪声强度随时间周期性变化
- 可配置调制段比例

---

### 四、多变量时序特有异常

#### 1. 内生异常 (Endogenous Anomalies)

- 通过 DAG 依赖传播到其他特征的异常
- 由父节点异常引起的子节点异常

#### 2. 特征间依赖异常

| 依赖类型 | 描述 |
|----------|------|
| 线性组合 | 特征的线性组合 |
| 时滞依赖 | 特征间的滞后相关性 |
| 激活函数 | 非线性变换后的异常传播 |

---

## 配置参数

### 生成参数

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `num_samples` | int | 1000 | 生成样本数量 |
| `seq_len` | int | None | 序列长度 (None=随机 100-10000) |
| `anomaly_sample_ratio` | float | 0.5 | 含异常样本比例 (0.0-1.0) |
| `is_multivariate` | bool | False | 是否生成多变量时序 |
| `num_features` | int | None | 多变量特征数量 |
| `activate_function` | bool | False | 是否应用激活函数 |
| `use_attribute_set` | bool | False | 使用属性集生成 (推荐) |

### 约束参数

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `MAX_ANOMALY_RATIO` | 0.35 | 最大异常点比例 |
| `MIN_NUM_NODES` | 2 | 多变量最小特征数 |
| `MAX_NUM_NODES` | 50 | 多变量最大特征数 |
| `MAX_DAG_PATH_LENGTH` | 3 | DAG 最大路径长度 |

---

## 使用示例

### 基础用法

```python
from src.generate_dataset import generate_dataset
import pickle

# 生成单变量时序
dataset = generate_dataset(
    num_samples=100,
    seq_len=1000,
    anomaly_sample_ratio=1.0,
    is_multivariate=False,
    use_attribute_set=True
)

# 保存数据集
with open('dataset.pkl', 'wb') as f:
    pickle.dump(dataset, f)
```

### 多变量时序

```python
# 生成多变量时序
dataset = generate_dataset(
    num_samples=100,
    seq_len=2500,
    anomaly_sample_ratio=1.0,
    is_multivariate=True,
    num_features=5,
    use_attribute_set=True
)
```

### 变长序列

```python
# 随机长度序列 (100-10000)
dataset = generate_dataset(
    num_samples=200,
    seq_len=None,
    anomaly_sample_ratio=0.8
)
```

---

## 输出格式

每个样本为字典格式：

```python
{
    'normal_time_series': np.ndarray,  # 不含异常的时序
    'time_series': np.ndarray,         # 含异常的时序
    'labels': np.ndarray,              # 异常标签 (1=异常, 0=正常)
    'attribute': dict                  # 元数据
}
```

### 单变量属性结构

```python
{
    'metric': str,           # 指标类型
    'anomalies': list,       # 异常描述列表
    'pattern': str,          # 基础模式类型
    # ... 其他属性
}
```

### 多变量属性结构

```python
{
    'attribute_list': list,  # 各特征属性列表
    'num_features': int,     # 特征数量
    'is_endogenous': list,   # 内生异常标记
    'dag': str               # DAG 结构
}
```

---

## 注意事项

1. **推荐模式**: 使用 `use_attribute_set=True` 进行生成，更灵活
2. **内存使用**: 长序列大数据集会消耗较多内存
3. **生成时间**: 多变量生成可能需要更长时间
4. **异常保证**: 当 `anomaly_sample_ratio=1.0` 时，确保所有样本至少包含一个异常