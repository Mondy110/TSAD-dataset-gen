import pickle
import matplotlib.pyplot as plt
import numpy as np

def load_dataset(file_path):
    """加载数据集"""
    with open(file_path, 'rb') as f:
        dataset = pickle.load(f)
    return dataset

def visualize_time_series(time_series, labels, index, save_path=None):
    """
    可视化时间序列数据，上下两个子图分别显示原始序列和异常标注
    
    Args:
        time_series: 时间序列数据
        labels: 标签数据 (0为正常，其他为异常)
        index: 数据索引
        save_path: 保存路径，如果为None则显示图像
    """
    # 创建包含两个子图的图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # 上图：原始时间序列
    ax1.plot(time_series, 'b-', linewidth=1, label='Original Time Series')
    ax1.set_title(f'Sample {index} - Original Time Series')
    ax1.set_ylabel('Value')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 下图：带异常标注的时间序列
    ax2.plot(time_series, 'b-', linewidth=1, label='Time Series')
    
    # 标记异常区域
    anomaly_indices = np.where(labels != 0)[0]
    if len(anomaly_indices) > 0:
        # 找到连续的异常区域
        anomaly_regions = []
        start = anomaly_indices[0]
        end = anomaly_indices[0]
        
        for i in range(1, len(anomaly_indices)):
            if anomaly_indices[i] == anomaly_indices[i-1] + 1:
                # 连续的异常点，扩展区域
                end = anomaly_indices[i]
            else:
                # 不连续，保存当前区域并开始新区域
                anomaly_regions.append((start, end))
                start = anomaly_indices[i]
                end = anomaly_indices[i]
        # 不要忘记添加最后一个区域
        anomaly_regions.append((start, end))
        
        print(f"异常区域: {anomaly_regions}")
        
        # 标记异常区域为红色
        for start, end in anomaly_regions:
            if start == end:
                # 单点异常，用垂直线标记
                ax2.axvline(x=start, color='red', alpha=0.7, linewidth=2, 
                           label='Anomaly' if start == anomaly_regions[0][0] else "")
            else:
                # 连续异常区域，用阴影标记
                ax2.axvspan(start, end+1, alpha=0.3, color='red', 
                           label='Anomaly' if start == anomaly_regions[0][0] else "")
        
        ax2.set_title(f'Sample {index} - Time Series with Anomaly Detection (Total: {len(anomaly_indices)} anomaly points)')
    else:
        ax2.set_title(f'Sample {index} - Time Series (No Anomalies)')
    
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Value')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 调整子图间距
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()

def main():
    # 数据文件路径
    data_path = "data_generate/result/processed_dataset_test.pkl"
    
    # 加载数据
    print("正在加载数据...")
    dataset = load_dataset(data_path)
    print(f"数据集包含 {len(dataset)} 个样本")
    
    # 选择要可视化的样本索引
    while True:
        try:
            index = input(f"请输入要可视化的样本索引 (0-{len(dataset)-1}), 或输入 'q' 退出: ")
            if index.lower() == 'q':
                break
                
            index = int(index)
            if 0 <= index < len(dataset):
                sample = dataset[index]
                time_series = sample['time_series']
                labels = sample['labels']
                print(sample["attribute_type"]["seasonal"])

                time_series = np.array(time_series)
                labels = np.array(labels)
                
                print(f"样本 {index}:")
                print(f"  时间序列长度: {len(time_series)}")
                print(f"  异常点数量: {np.sum(labels != 0)}")
                
                # 询问是否保存
                save_choice = input("是否保存图像? (y/n): ")
                if save_choice.lower() == 'y':
                    save_path = f"data_generate/vis/time_series_{index}.png"
                    visualize_time_series(time_series, labels, index, save_path)
                else:
                    # 只显示图像，不保存
                    visualize_time_series(time_series, labels, index)
                    
            else:
                print(f"请输入有效的索引范围 (0-{len(dataset)-1})")
                
        except ValueError:
            print("请输入有效的数字或 'q' 退出")
        except Exception as e:
            print(f"发生错误: {e}")

if __name__ == "__main__":
    main()