# Online Dataset Generation with Individual Series Files

## New Features

The program has been completely redesigned to support **individual file storage** for better management and reliability:

### 1. **Individual File Storage**
- **Separate Files**: Each time series is saved as an individual JSON file
- **Directory Structure**: Organized in timestamped directories with subdirectories
- **No Large Files**: Prevents memory issues and file corruption
- **Better Organization**: Easy to locate and manage specific series

### 2. **Resume Support**
- **Automatic Progress Tracking**: Each sample processed is immediately saved
- **Safe Interruption**: Program can be interrupted at any time (Ctrl+C)
- **Auto Resume**: Automatically detects and continues from interruption point

### 3. **Enhanced Progress Monitoring**
- **tqdm Progress Bar**: Beautiful progress bar with real-time statistics
- **Live Statistics**: Shows anomalous/normal window counts and ratios
- **Time Estimation**: Displays elapsed time and estimated completion time
- **English Output**: All messages are in English

### 4. **File Structure**
When the program runs, it creates a timestamped directory structure:
```
anomaly_llava_dataset_YYYYMMDD_HHMMSS/
├── series/
│   ├── series_000000.json
│   ├── series_000001.json
│   ├── series_000002.json
│   └── ...
├── metadata.json
└── progress.json (temporary, deleted on completion)
```

## Usage

### Installation
```bash
pip install -r requirements.txt
```

### Generate Dataset
```bash
python generate_llava_dataset.py
```

### Resume After Interruption
Simply run the same command again:
```bash
python generate_llava_dataset.py
```
The program automatically detects the progress file and continues.

### Progress Display
The program shows a detailed progress bar:
```
Processing samples:  45%|████▌     | 1350/3000 [12:34<15:21, 1.2sample/s, Anomalous=1, Normal=1, Ratio=0.50, Overall_Ratio=0.487]
```

Information displayed:
- **Progress**: Percentage and visual bar
- **Count**: Current/Total samples (1350/3000)
- **Time**: Elapsed time [12:34] and estimated remaining time <15:21>
- **Speed**: Processing rate (1.2sample/s)
- **Current Sample Stats**: Anomalous and Normal window counts for current sample
- **Sample Ratio**: Anomaly ratio for current sample (0.50)
- **Overall Ratio**: Cumulative anomaly ratio across all processed samples (0.487)

## File Structure Details

### Individual Series Files
Each `series_XXXXXX.json` contains:
```json
{
  "sample_id": 0,
  "original_data": {
    "time_series": [1.23, 4.56, ...],
    "normal_series": [1.20, 4.50, ...]
  },
  "windows": [
    {
      "window_range": {"start": 10, "end": 25},
      "anomaly_descriptions": ["spike anomaly detected"],
      "question": "What type of anomaly is present?",
      "answer": "There is a spike anomaly...",
      "question_type": "multiple_choice",
      "has_anomaly": true
    }
  ]
}
```

### Metadata File
`metadata.json` contains generation info and statistics:
```json
{
  "generation_info": {
    "timestamp": "20241220_143022",
    "base_directory": "anomaly_llava_dataset_20241220_143022",
    "series_directory": "anomaly_llava_dataset_20241220_143022/series",
    "total_samples": 30000,
    "target_anomaly_ratio": 0.5
  },
  "statistics": {
    "actual_anomaly_ratio": 0.487,
    "total_windows": 60000,
    "anomalous_windows": 29220,
    "normal_windows": 30780
  },
  "file_structure": {
    "series_files_pattern": "series_XXXXXX.json",
    "total_series_files": 30000
  }
}
```

## Loading Data

### Load Complete Dataset
```python
from generate_llava_dataset import load_dataset_from_directory, get_dataset_statistics

# Load all series files from directory
dataset = load_dataset_from_directory("anomaly_llava_dataset_20241220_143022")

# Get statistics
stats = get_dataset_statistics(dataset)
print(f"Total samples: {stats['total_samples']}")
print(f"Anomaly ratio: {stats['anomaly_ratio']:.3f}")
```

### Load Individual Series
```python
import json

# Load a specific series file
with open("anomaly_llava_dataset_20241220_143022/series/series_000001.json", "r") as f:
    series_data = json.load(f)
```

## Dataset Management Tools

We provide a comprehensive management utility:

### List Available Datasets
```bash
python dataset_utils.py list
```

### Get Dataset Information
```bash
python dataset_utils.py info anomaly_llava_dataset_20241220_143022
```

### Validate Dataset Integrity
```bash
python dataset_utils.py validate anomaly_llava_dataset_20241220_143022
```

### Merge Multiple Datasets
```bash
python dataset_utils.py merge merged_dataset dataset1 dataset2 dataset3
```

## Advantages

### 1. **Memory Efficient**
- No need to load entire dataset into memory
- Each file can be processed independently
- Suitable for very large datasets

### 2. **Fault Tolerant**
- Individual file corruption doesn't affect entire dataset
- Easy to identify and replace corrupted files
- Resume capability prevents data loss

### 3. **Parallel Processing Ready**
- Multiple processes can work on different files simultaneously
- Easy to distribute processing across machines
- Better scalability

### 4. **Easy Management**
- Simple to add, remove, or modify individual samples
- Clear file organization
- Comprehensive management tools

### 5. **Storage Flexible**
- Can be stored on different drives/systems
- Easy to backup incrementally
- Efficient storage usage

## Best Practices

1. **Regular Monitoring**: Check progress regularly using the progress bar
2. **Backup**: Regularly backup completed directories
3. **Validation**: Use `dataset_utils.py validate` to check integrity
4. **Organization**: Keep datasets in separate directories
5. **Documentation**: Use meaningful names and maintain metadata

## Troubleshooting

### Resume Not Working
- Check if `progress.json` exists in the dataset directory
- Ensure the directory structure is intact
- Run validation to check for corruption

### Missing Files
- Use `dataset_utils.py validate` to identify missing files
- Check the metadata file for expected file count
- Restart generation if too many files are missing

### Performance Issues
- Monitor disk space and I/O performance
- Consider reducing `MAX_WORKERS` if system is overloaded
- Ensure stable network connection for API calls 