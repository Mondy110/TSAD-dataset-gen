import sys
import pickle
import os

# --- 核心修复：将当前目录下的 src 文件夹加入 Python 的包搜索路径 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from generate_dataset import generate_dataset

def generate_vetime_univariate(total_samples=100000):
    """
    复现 VETime 论文中的单变量 (Univariate) 预训练数据集。
    利用 128GB 大内存，一次性生成特定数量个样本。
    
    参数:
    ----------
    total_samples : int, 默认 100000
        想要一次性生成的特定样本总数。
    """
    # 创建保存目录
    os.makedirs('vetime_dataset/univariate', exist_ok=True)
    
    print(f"🚀 [128GB 内存配置] 开始一次性生成 VETime 单变量预训练数据集 (目标数量: {total_samples} 个样本)...")
    
    # 严格对齐 VETime 参数的生成命令，直接传入总样本数
    dataset = generate_dataset(
        num_samples=total_samples,
        seq_len=None,               # 触发变长序列机制 (对应论文的 500-10000 变长要求)
        anomaly_sample_ratio=1.0,   # 保证所有样本都至少含有一个异常，为对比学习(AWCL)提供充足锚点
        is_multivariate=False,      # 单变量时序
        use_attribute_set=False      # 必须设为 True，以随机融合尖峰、季节性反转、抖动等全部异常类型
    )
    
    # 一次性完整落盘
    save_path = f'vetime_dataset/univariate/vetime_train_all_{total_samples}.pkl'
    print(f"💾 正在将数据写入硬盘，请稍候...")
    with open(save_path, 'wb') as f:
        pickle.dump(dataset, f)
        
    print(f"✨ 成功！所有单变量样本已一次性保存至: {save_path}\n")

def generate_vetime_multivariate(total_samples=25000):
    """
    复现 VETime 论文 Appendix A 中的多变量 (Multivariate) 预训练数据集。
    利用 128GB 大内存，一次性生成特定数量个样本。
    
    参数:
    ----------
    total_samples : int, 默认 25000
        想要一次性生成的特定多变量样本总数。
    """
    # 创建保存目录
    os.makedirs('vetime_dataset/multivariate', exist_ok=True)
    
    print(f"🚀 [128GB 内存配置] 开始一次性生成 VETime 多变量预训练数据集 (目标数量: {total_samples} 个样本)...")
    
    dataset_multi = generate_dataset(
        num_samples=total_samples,
        seq_len=None,               
        anomaly_sample_ratio=1.0,
        is_multivariate=True,       # 开启多变量模式
        num_features=8,            # 随机设置 8 个特征维度，模拟真实设备传感网络
        use_attribute_set=True
    )
    
    # 一次性完整落盘
    save_path = f'vetime_dataset/multivariate/vetime_multi_train_all_{total_samples}.pkl'
    print(f"💾 正在将数据写入硬盘，请稍候...")
    with open(save_path, 'wb') as f:
        pickle.dump(dataset_multi, f)
        
    print(f"✨ 成功！所有多变量样本已一次性保存至: {save_path}\n")

if __name__ == "__main__":
    # =========================================================================
    # 💡 零基础使用指南：
    # 你只需在下方的参数中填入你希望生成的“特定数量”即可。
    # 比如你想一次性生成 50000 个单变量样本，就把参数改为 total_samples=50000。
    # =========================================================================
    
    # 执行单变量生成（默认 100,000 个样本，约占 20G~32G 内存）
    generate_vetime_univariate(total_samples=150000)
    
    # 执行多变量生成（默认 25,000 个样本，约占 50G~80G 内存，若需启用请取消下方注释）
    # generate_vetime_multivariate(total_samples=10000)
    
    print("🎉 VETime 论文规模数据集一次性生成完毕！")