import json
import random
from chatts.config import ALL_ATTRIBUTE_SET

all_attribute_set = ALL_ATTRIBUTE_SET

# print(all_attribute_set['change'])

def weighted_choice(choices):
    total = sum(choices.values())
    r = random.uniform(0, total)
    upto = 0
    for choice, weight in choices.items():
        if upto + weight >= r:
            return choice
        upto += weight
    return list(choices.keys())[0]  # 备用选择


# 辅助函数：生成随机范围
def generate_range(min_val, max_val):
    return {"min": min_val, "max": max_val}


# 生成季节性属性
def generate_seasonal(seasonal_type=None, anomaly_type=None):
    """生成季节性属性，可指定类型和异常，或为综合测试生成混合属性"""
    seasonal_types = all_attribute_set["overall_attribute"]["seasonal"]
    selected_type = seasonal_type
    attributes = [selected_type]
    if selected_type != "no periodic fluctuation":
        if selected_type == "sin periodic fluctuation":
            anomalies = all_attribute_set["seasonal_anomalies"]["sin"]
        elif selected_type == "square periodic fluctuation":
            anomalies = all_attribute_set["seasonal_anomalies"]["square"]
        elif selected_type == "triangle periodic fluctuation":
            anomalies = all_attribute_set["seasonal_anomalies"]["triangle"]
        elif selected_type == "wavelet periodic fluctuation":
            anomalies = all_attribute_set["seasonal_anomalies"]["wavelet"]

        amplitude = generate_range(5, 30)  # 振幅范围：5 到 30
        period = generate_range(24, 200)  # 周期范围：10 到 100 天
    else:
        anomalies = None
        amplitude = {"min": 0.0, "max": 0.0}
        period = {"min": 0.0, "max": 0.0}

    return {
        "attributes": attributes,
        "amplitude": amplitude,
        "seasonal_anomalies": [anomalies],
        "period": period
    }

# 生成趋势属性
def generate_trend():
    """生成趋势属性"""
    trend_types = all_attribute_set["overall_attribute"]["trend"]
    selected_trend = list(trend_types.keys())
    start = generate_range(0, 1000)
    amplitude = generate_range(0, 100)
    return {
        "attributes": selected_trend,
        "start": start,
        "amplitude": amplitude
    }


# 生成噪声属性
def generate_noise():
    """生成噪声属性"""
    noise_types = all_attribute_set["overall_attribute"]["noise"]
    selected_noise = list(noise_types.keys())
    return {
        "attributes": selected_noise
    }


# 生成变化属性
def generate_change():
    """生成变化属性"""
    change_types = all_attribute_set["change"]
    selected_changes = list(change_types.keys())
    amplitude = generate_range(0, 10)
    return {
        "attributes": selected_changes,
        "amplitude": amplitude
    }


# 生成完整的属性组合
def generate_attributes(seasonal_type, anomaly_type=None):
    """根据季节性类型和异常生成一个 metric 的完整属性"""
    seasonal = generate_seasonal(seasonal_type, anomaly_type)
    trend = generate_trend()
    noise = generate_noise()
    change = generate_change()
    return {
        "unit": "minutes",
        "seasonal": seasonal,
        "trend": trend,
        "noise": noise,
        "change": change
    }


if __name__ == "__main__":
    # 定义季节性类型，排除 "no periodic fluctuation"
    seasonal_types = [k for k in all_attribute_set["overall_attribute"]["seasonal"].keys()]

    # 初始化合成数据结构
    synthetic_data = {
        "category": "Synthetic",
        "metrics": [],
        "cluster": {},
        "attributes": {}
    }

    metric_id = 1
    for cluster_name in seasonal_types:
        if cluster_name != "no periodic fluctuation":
            specific_anomalies = list(all_attribute_set["seasonal_anomalies"][cluster_name.split()[0]].keys())
            common_anomalies = list(all_attribute_set["seasonal_anomalies"]["common"].keys())
            all_anomalies = specific_anomalies + common_anomalies  # 合并异常

            cluster_metrics = {}
            # 为每种异常生成3个metrics
            for anomaly in all_anomalies:
                for _ in range(3):
                    metric_name = f"Synthetic_Metric_{metric_id}"
                    synthetic_data["attributes"][metric_name] = generate_attributes(cluster_name, anomaly)
                    cluster_metrics.setdefault(anomaly, []).append(metric_name)
                    synthetic_data["metrics"].append(metric_name)
                    metric_id += 1
            synthetic_data["cluster"][cluster_name] = cluster_metrics
        else:
            cluster_metrics = {}
            for _ in range(10):
                metric_name = f"Synthetic_Metric_{metric_id}"
                synthetic_data["attributes"][metric_name] = generate_attributes(cluster_name)
                cluster_metrics.setdefault('none', []).append(metric_name)
                synthetic_data["metrics"].append(metric_name)
                synthetic_data["cluster"][cluster_name] = cluster_metrics
                metric_id += 1

    # 保存到 synthetic.json 文件
    with open('./config/synthetic.json', 'w', encoding='utf-8') as f:
        json.dump([synthetic_data], f, ensure_ascii=False, indent=4)

    print("synthetic.json has been generated.")
