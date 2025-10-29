import json
import numpy as np
import os
import http.client
import datetime
import random
import concurrent.futures
import threading
from typing import List, Dict, Any, Union, Tuple
from tqdm import tqdm

# Configuration constants
MIN_WINDOW_SIZE = 15
MAX_WINDOW_SIZE = 40
SAMPLES_PER_SERIES = 2
MAX_WORKERS = 10  # Maximum number of concurrent API calls
ANOMALY_RATIO = 0.5  # Target ratio of anomalous windows to total windows
LLM_MODEL = "gpt-4.1"  # GPT model to use for text generation
TOTAL_SERIES = 300
API_KEY = "sk-2mH45qqiNn4dVQclXjoOhhMG2b88bkRXN2cXokEpZLONLOhA"

# PYTHONPATH=/home3/lantian/ChatTS-Dataset python chatts/generate_llava_test_dataset.py
class AnomalyTextGenerator:
    """A class for generating textual descriptions of time series anomalies using GPT model."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.thread_local = threading.local()
        
    def _get_connection(self):
        """Get thread-local HTTP connection."""
        if not hasattr(self.thread_local, 'conn'):
            self.thread_local.conn = http.client.HTTPSConnection("api.chatanywhere.tech")
        return self.thread_local.conn
    
    def _make_api_request(self, messages: List[Dict], temperature: float = 0.3, max_tokens: int = 200) -> str:
        """Make a single API request with error handling."""
        try:
            payload = json.dumps({
                "model": LLM_MODEL,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens
            })
            
            headers = {
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json'
            }
            
            conn = self._get_connection()
            conn.request("POST", "/v1/chat/completions", payload, headers)
            response = conn.getresponse()
            response_data = json.loads(response.read().decode("utf-8"))
            
            return response_data['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"Error in API request: {e}")
            return None

    def generate_qa_batch(self, batch_requests: List[Dict]) -> List[Dict[str, Any]]:
        """Generate multiple QA pairs concurrently while maintaining order."""
        
        # Prepare data for question generation
        question_data = []
        for req in batch_requests:
            question_data.append({
                'question_type': req['question_type'],
                'window_start': req['window_start'],
                'window_end': req['window_end'],
                'anomaly_description': req['anomaly_description'],
                'has_anomaly': req['has_anomaly']
            })
        
        # Generate questions concurrently while preserving order
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit individual tasks instead of batches to maintain better order control
            question_futures = []
            for data in question_data:
                future = executor.submit(self._generate_single_question, data)
                question_futures.append(future)
            
            # Collect results in order
            all_questions = []
            for future in question_futures:
                try:
                    question = future.result()
                    all_questions.append(question)
                except Exception as e:
                    print(f"Error generating question: {e}")
                    # Use fallback question
                    fallback_data = question_data[len(all_questions)]
                    fallback_question = f"Is there an anomaly in this time series window from step {fallback_data['window_start']} to {fallback_data['window_end']}?"
                    all_questions.append(fallback_question)
        
        # Prepare data for answer generation
        answer_data = []
        for i, req in enumerate(batch_requests):
            if i < len(all_questions):
                answer_data.append({
                    'global_information': req['global_information'],
                    'anomaly_description': req['anomaly_description'],
                    'window_start': req['window_start'],
                    'window_end': req['window_end'],
                    'data_str': req['data_str'],
                    'question': all_questions[i],
                    'has_anomaly': req['has_anomaly']
                })
        
        # Generate answers concurrently while preserving order
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            answer_futures = []
            for data in answer_data:
                future = executor.submit(self._generate_single_answer, data)
                answer_futures.append(future)
            
            # Collect results in order
            all_answers = []
            for future in answer_futures:
                try:
                    answer = future.result()
                    all_answers.append(answer)
                except Exception as e:
                    print(f"Error generating answer: {e}")
                    all_answers.append("Error generating answer.")
        
        # Combine results
        results = []
        for i, req in enumerate(batch_requests):
            if i < len(all_questions) and i < len(all_answers):
                results.append({
                    "question": all_questions[i],
                    "answer": all_answers[i],
                    "question_type": req['question_type'],
                    "has_anomaly": req['has_anomaly']
                })
            else:
                results.append({
                    "question": "Error generating question.",
                    "answer": "Error generating answer.",
                    "question_type": req['question_type'],
                    "has_anomaly": req['has_anomaly']
                })
        
        return results
    
    def _generate_single_question(self, data: Dict) -> str:
        """Generate a single question."""
        question_type = data['question_type']
        window_start = data['window_start']
        window_end = data['window_end']
        anomaly_description = data['anomaly_description']
        has_anomaly = data['has_anomaly']
        
        # Pre-generate correct answer option for multiple choice questions
        correct_option = None
        if question_type == 'multiple_choice':
            options = ['A', 'B', 'C', 'D']
            correct_option = random.choice(options)
        
        prompt = f"""
Generate a {question_type.replace('_', ' ')} question for anomaly detection in time series window from step {window_start} to {window_end}.

Context: The window {'contains anomalies' if has_anomaly else 'appears normal'}. {f'Anomaly: {anomaly_description}' if has_anomaly and anomaly_description else ''}

Requirements:
1. Generate only the question text, no other content
2. The question must focus specifically on anomaly detection and analysis
3. Consider the relationship between anomaly position and window boundaries
4. For multiple choice questions:
   - Include 4 options (A, B, C, D)
   - Ensure option {correct_option} is correct{f' (based on: {anomaly_description})' if correct_option and has_anomaly else ''}
   - Create diverse and creative options that go beyond the anomaly description
   - Include both correct and plausible but incorrect options
   - Make options mutually exclusive and clearly distinguishable
   - Ensure all options follow the same grammatical structure and style for consistency
   - Always include at least one option describing normal behavior and one describing anomalous behavior
   - Avoid using specific numerical values in options, focus on pattern descriptions
5. For true/false questions:
   - Make a specific statement about potential anomalies
   - Focus on anomaly characteristics or patterns
6. For open-ended questions:
   - Ask about anomaly detection and pattern analysis
   - Encourage discussion of evidence for/against anomalies

Note: Generate a new, specific question focused on anomaly detection. For multiple choice questions, ensure options are creative and not just copied from descriptions."""


        messages = [
            {"role": "system", "content": "You are a helpful assistant that generates precise and relevant questions for time series anomaly detection."},
            {"role": "user", "content": prompt}
        ]
        
        question = self._make_api_request(messages, temperature=0.9, max_tokens=300)
        if question:
            return question
        else:
            # Fallback to simple template
            return f"Is there an anomaly in this time series window from step {window_start} to {window_end}?"
    
    def _generate_single_answer(self, data: Dict) -> str:
        """Generate a single answer."""
        global_information = data['global_information']
        anomaly_description = data['anomaly_description']
        window_start = data['window_start']
        window_end = data['window_end']
        data_str = data['data_str']
        question = data['question']
        has_anomaly = data['has_anomaly']
        
        prompt = f"""
Analyze the time series window (steps {window_start}-{window_end}):
Data [current_value(normal_value)]: [{data_str}]
Global context: {global_information}
{'Anomaly present: ' + anomaly_description if has_anomaly and anomaly_description else 'No anomalies detected'}

Question: {question}

Generate a concise answer (max 150 words) analyzing the time series pattern:
- For multiple choice: Start with the correct option letter (A/B/C/D) + explanation
- For true/false: Start with "True" or "False" + explanation  
- Focus on current_value patterns: spikes, trends, irregularities, deviations
- Describe pattern characteristics and their significance
- If anomalies exist, explain their nature and impact on the overall pattern"""

        messages = [
            {"role": "system", "content": "You are a helpful assistant that analyzes time series patterns and generates question-answer pairs."},
            {"role": "user", "content": prompt}
        ]
        
        answer = self._make_api_request(messages, temperature=0.5, max_tokens=300)
        if answer:
            return answer
        else:
            return "Error generating answer."

def process_sample(generator: AnomalyTextGenerator, 
                  result: Dict[str, Any], 
                  label: Dict[str, Any],
                  global_information: str = "",
                  current_global_stats: Dict[str, int] = None) -> List[Dict[str, Any]]:
    """Process a single time series sample and generate multiple window descriptions using batch processing.

    Args:
        generator: Instance of AnomalyTextGenerator
        result: Dictionary containing time series data
        label: Dictionary containing anomaly labels and descriptions
        global_information: Global information about the time series
        current_global_stats: Dictionary containing current global anomaly/normal window counts

    Returns:
        List of dictionaries containing window information and generated descriptions
    """
    # Extract and preprocess time series data
    time_series = np.array([point[0] for point in result['timeseries'][0] if point[0] != 1.0])
    normal_series = np.array([point[0] for point in result['normal_timeseries'][0] if point[0] != 1.0])
    sample_length = len(time_series)
    
    # Create binary labels array and store anomaly information
    labels = np.zeros(sample_length)
    anomaly_regions = []
    
    if label['attribute_pool'][0]['local']:
        for anomaly in label['attribute_pool'][0]['local']:
            start = max(0, anomaly['position_start'] - 1)
            end = min(sample_length, anomaly['position_end'])
            labels[start:end] = 1
            anomaly_regions.append({
                'start': start,
                'end': end,
                'description': anomaly['detail']
            })
    
    # Prepare all window data for batch processing
    batch_requests = []
    window_info = []
    
    # Calculate how many anomalous and normal windows to generate based on global ratio
    if current_global_stats:
        current_total = current_global_stats['anomalous'] + current_global_stats['normal']
        current_ratio = current_global_stats['anomalous'] / max(current_total, 1)
        
        # If current ratio is below target, prefer anomalous windows; otherwise prefer normal
        if current_ratio < ANOMALY_RATIO:
            target_anomalous = min(SAMPLES_PER_SERIES, int(SAMPLES_PER_SERIES * 0.8))  # Bias towards anomalous
            target_normal = SAMPLES_PER_SERIES - target_anomalous
        else:
            target_normal = min(SAMPLES_PER_SERIES, int(SAMPLES_PER_SERIES * 0.8))  # Bias towards normal
            target_anomalous = SAMPLES_PER_SERIES - target_normal
    else:
        # Fallback to original logic if no global stats provided
        target_anomalous = int(SAMPLES_PER_SERIES * ANOMALY_RATIO)
        target_normal = SAMPLES_PER_SERIES - target_anomalous
    
    # Generate anomalous windows first
    anomalous_windows_generated = 0
    normal_windows_generated = 0
    
    # Try to generate windows with anomalies first
    max_attempts = SAMPLES_PER_SERIES * 20  # Prevent infinite loop
    attempts = 0
    
    while (anomalous_windows_generated < target_anomalous or normal_windows_generated < target_normal) and attempts < max_attempts:
        attempts += 1
        
        window_size = np.random.randint(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE + 1)
        max_start = sample_length - window_size
        
        if max_start < 0:
            window_start = 0
            window_size = sample_length
        else:
            window_start = np.random.randint(0, max_start + 1)
        
        window_end = window_start + window_size
        
        # Check if this window contains anomalies
        window_labels = labels[window_start:window_end]
        has_anomaly = bool(sum(window_labels) > 0)
        
        # Decide whether to keep this window based on ratio requirements
        should_keep = False
        if has_anomaly and anomalous_windows_generated < target_anomalous:
            should_keep = True
            anomalous_windows_generated += 1
        elif not has_anomaly and normal_windows_generated < target_normal:
            should_keep = True
            normal_windows_generated += 1
        
        if not should_keep:
            continue
            
        # Extract window data
        window_time_series = time_series[window_start:window_end]
        window_normal_series = normal_series[window_start:window_end]
        
        # Find descriptions for anomalies in this window
        window_descriptions = []
        for region in anomaly_regions:
            if (region['start'] < window_end and region['end'] > window_start):
                window_descriptions.append(region['description'])
        
        anomaly_description = "; ".join(window_descriptions) if window_descriptions else ""
        
        # Format data pairs as "current(normal)" strings
        formatted_data = [
            f"{float(a):.2f}({float(n):.2f})" 
            for a, n in zip(window_time_series, window_normal_series)
        ]
        data_str = ", ".join(formatted_data)
        
        # Randomly select question type
        question_type = random.choice(['multiple_choice', 'true_false', 'open_ended'])
        
        # Prepare batch request
        batch_requests.append({
            'question_type': question_type,
            'window_start': window_start,
            'window_end': window_end,
            'anomaly_description': anomaly_description,
            'has_anomaly': has_anomaly,
            'global_information': global_information,
            'data_str': data_str
        })
        
        # Store window info for later use
        window_info.append({
            'window_start': window_start,
            'window_end': window_end,
            'anomaly_descriptions': window_descriptions,
            'question_type': question_type,
            'has_anomaly': has_anomaly
        })
    
    # If we couldn't generate enough windows with the desired ratio, fill remaining slots
    while len(batch_requests) < SAMPLES_PER_SERIES and attempts < max_attempts * 2:
        attempts += 1
        
        window_size = np.random.randint(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE + 1)
        max_start = sample_length - window_size
        
        if max_start < 0:
            window_start = 0
            window_size = sample_length
        else:
            window_start = np.random.randint(0, max_start + 1)
        
        window_end = window_start + window_size
        
        # Extract window data
        window_time_series = time_series[window_start:window_end]
        window_normal_series = normal_series[window_start:window_end]
        window_labels = labels[window_start:window_end]
        
        # Find descriptions for anomalies in this window
        window_descriptions = []
        for region in anomaly_regions:
            if (region['start'] < window_end and region['end'] > window_start):
                window_descriptions.append(region['description'])
        
        anomaly_description = "; ".join(window_descriptions) if window_descriptions else ""
        has_anomaly = bool(sum(window_labels) > 0)
        
        # Format data pairs as "current(normal)" strings
        formatted_data = [
            f"{float(a):.2f}({float(n):.2f})" 
            for a, n in zip(window_time_series, window_normal_series)
        ]
        data_str = ", ".join(formatted_data)
        
        # Randomly select question type
        question_type = random.choice(['multiple_choice', 'true_false', 'open_ended'])
        
        # Prepare batch request
        batch_requests.append({
            'question_type': question_type,
            'window_start': window_start,
            'window_end': window_end,
            'anomaly_description': anomaly_description,
            'has_anomaly': has_anomaly,
            'global_information': global_information,
            'data_str': data_str
        })
        
        # Store window info for later use
        window_info.append({
            'window_start': window_start,
            'window_end': window_end,
            'anomaly_descriptions': window_descriptions,
            'question_type': question_type,
            'has_anomaly': has_anomaly
        })
    
    # Process all windows in batch
    qa_results = generator.generate_qa_batch(batch_requests)
    
    # Combine results
    window_results = []
    for i, info in enumerate(window_info):
        if i < len(qa_results):
            window_results.append({
                'window_start': info['window_start'],
                'window_end': info['window_end'],
                'anomaly_descriptions': info['anomaly_descriptions'],
                'question': qa_results[i]['question'],
                'answer': qa_results[i]['answer'],
                'question_type': qa_results[i]['question_type'],
                'has_anomaly': qa_results[i]['has_anomaly']
            })
        else:
            window_results.append({
                'window_start': info['window_start'],
                'window_end': info['window_end'],
                'anomaly_descriptions': info['anomaly_descriptions'],
                'question': 'Error generating question',
                'answer': 'Error generating answer',
                'question_type': info['question_type'],
                'has_anomaly': info['has_anomaly']
            })
    
    return window_results

def load_dataset_from_directory(dataset_dir: str) -> List[Dict[str, Any]]:
    """
    Load dataset from directory containing individual series files
    
    Args:
        dataset_dir: Path to dataset directory (contains series subdirectory)
        
    Returns:
        List containing all samples sorted by sample_id
    """
    series_dir = os.path.join(dataset_dir, "series")
    
    if not os.path.exists(series_dir):
        print(f"Series directory not found: {series_dir}")
        return []
    
    dataset = []
    series_files = [f for f in os.listdir(series_dir) if f.startswith("series_") and f.endswith(".json")]
    series_files.sort()  # Sort to ensure consistent order
    
    print(f"Found {len(series_files)} series files")
    
    try:
        for filename in tqdm(series_files, desc="Loading series files", unit="file"):
            filepath = os.path.join(series_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    sample = json.load(f)
                    dataset.append(sample)
            except json.JSONDecodeError as e:
                print(f"Warning: JSON parsing error in file {filename}: {e}")
                continue
            except Exception as e:
                print(f"Warning: Error loading file {filename}: {e}")
                continue
        
        # Sort by sample_id to ensure correct order
        dataset.sort(key=lambda x: x.get('sample_id', 0))
        print(f"Successfully loaded {len(dataset)} samples")
        return dataset
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return []

def load_dataset_from_jsonl(jsonl_file_path: str) -> List[Dict[str, Any]]:
    """
    Load dataset from JSONL format file (legacy support)
    
    Args:
        jsonl_file_path: Path to JSONL file
        
    Returns:
        List containing all samples
    """
    print("Warning: JSONL format is legacy. Consider using load_dataset_from_directory() for new datasets.")
    dataset = []
    try:
        with open(jsonl_file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    sample = json.loads(line.strip())
                    dataset.append(sample)
                except json.JSONDecodeError as e:
                    print(f"Warning: JSON parsing error at line {line_num}: {e}")
                    continue
        print(f"Successfully loaded {len(dataset)} samples")
        return dataset
    except FileNotFoundError:
        print(f"File not found: {jsonl_file_path}")
        return []
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return []

def get_dataset_statistics(dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate dataset statistics
    
    Args:
        dataset: Dataset list
        
    Returns:
        Statistics dictionary
    """
    total_samples = len(dataset)
    total_windows = 0
    anomalous_windows = 0
    normal_windows = 0
    question_types = {'multiple_choice': 0, 'true_false': 0, 'open_ended': 0}
    
    for sample in dataset:
        for window in sample.get('windows', []):
            total_windows += 1
            if window.get('has_anomaly', False):
                anomalous_windows += 1
            else:
                normal_windows += 1
            
            question_type = window.get('question_type', 'unknown')
            if question_type in question_types:
                question_types[question_type] += 1
    
    anomaly_ratio = anomalous_windows / total_windows if total_windows > 0 else 0
    
    return {
        'total_samples': total_samples,
        'total_windows': total_windows,
        'anomalous_windows': anomalous_windows,
        'normal_windows': normal_windows,
        'anomaly_ratio': anomaly_ratio,
        'question_types': question_types
    }


def main():
    # Initialize API key and generator
    api_key = os.getenv("OPENAI_API_KEY", API_KEY)
    if not api_key:
        raise ValueError("Please set OPENAI_API_KEY environment variable")
    
    generator = AnomalyTextGenerator(api_key)
    
    # Create timestamped directory structure
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = f"anomaly_llava_test_dataset_{timestamp}"
    series_dir = os.path.join(base_dir, "series")
    os.makedirs(series_dir, exist_ok=True)
    
    # Create file paths
    metadata_file = os.path.join(base_dir, "metadata.json")
    progress_file = os.path.join(base_dir, "progress.json")
    
    # Load data from files
    result_path = "result/template_qa_50002_sp_2series.jsonl"
    results = []
    with open(result_path, "r", encoding="utf-8") as f:
        for line in f:
            results.append(json.loads(line))
            
    labels_path = "labels/template_qa_50002_sp_2series.json"
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    
    # Check for existing progress
    start_index = 0
    total_anomalous_windows = 0
    total_normal_windows = 0
    
    if os.path.exists(progress_file):
        with open(progress_file, "r") as f:
            progress_data = json.load(f)
            start_index = progress_data.get('last_completed_index', 0) + 1
            total_anomalous_windows = progress_data.get('total_anomalous_windows', 0)
            total_normal_windows = progress_data.get('total_normal_windows', 0)
        print(f"Resume mode: Starting from sample {start_index + 1}")
    else:
        print(f"New mode: Starting from sample 1")
    
    print(f"Output directory: {base_dir}")
    print(f"Series files will be saved in: {series_dir}")
    
    # Process samples and generate dataset
    with tqdm(range(start_index, TOTAL_SERIES), 
             desc="Processing samples", 
             unit="sample",
             initial=start_index,
             total=TOTAL_SERIES) as pbar:
        for i in pbar:
            try:
                pbar.set_description(f"Processing sample {i + 1}/{TOTAL_SERIES}")
                
                global_info = f"Time series {i+1}: General behavior and characteristics"
                
                # Pass current global statistics to process_sample
                current_global_stats = {
                    'anomalous': total_anomalous_windows,
                    'normal': total_normal_windows
                }
                
                sample_results = process_sample(generator, results[i], labels[i], global_info, current_global_stats)
                
                sample_data = {
                    'sample_id': i,
                    'original_data': {
                        'time_series': [point[0] for point in results[i]['timeseries'][0] if point[0] != 1.0],
                        'normal_series': [point[0] for point in results[i]['normal_timeseries'][0] if point[0] != 1.0],
                    },
                    'windows': []
                }
                
                sample_anomalous = 0
                sample_normal = 0
                
                for window_result in sample_results:
                    window_data = {
                        'window_range': {
                            'start': int(window_result['window_start']),
                            'end': int(window_result['window_end'])
                        },
                        'anomaly_descriptions': window_result['anomaly_descriptions'],
                        'question': window_result['question'],
                        'answer': window_result['answer'],
                        'question_type': window_result['question_type'],
                        'has_anomaly': window_result['has_anomaly']
                    }
                    sample_data['windows'].append(window_data)
                    
                    # Count anomalous and normal windows
                    if window_result['has_anomaly']:
                        sample_anomalous += 1
                        total_anomalous_windows += 1
                    else:
                        sample_normal += 1
                        total_normal_windows += 1
                
                # Save individual series file
                series_filename = f"series_{i:06d}.json"
                series_filepath = os.path.join(series_dir, series_filename)
                
                with open(series_filepath, "w", encoding="utf-8") as f:
                    json.dump(sample_data, f, indent=2, ensure_ascii=False)
                
                # Update progress file
                progress_data = {
                    'last_completed_index': i,
                    'total_anomalous_windows': total_anomalous_windows,
                    'total_normal_windows': total_normal_windows,
                    'timestamp': datetime.datetime.now().isoformat(),
                    'base_directory': base_dir,
                    'series_directory': series_dir
                }
                with open(progress_file, "w", encoding="utf-8") as pf:
                    json.dump(progress_data, pf, indent=2, ensure_ascii=False)
                
                # Update progress bar with statistics
                sample_ratio = sample_anomalous / len(sample_results) if len(sample_results) > 0 else 0
                total_windows_current = total_anomalous_windows + total_normal_windows
                current_global_ratio = total_anomalous_windows / total_windows_current if total_windows_current > 0 else 0
                ratio_diff = current_global_ratio - ANOMALY_RATIO
                
                pbar.set_postfix({
                    'Sample': f'{sample_anomalous}A/{sample_normal}N',
                    'Global_Ratio': f'{current_global_ratio:.3f}',
                    'Target': f'{ANOMALY_RATIO:.3f}',
                    'Diff': f'{ratio_diff:+.3f}'
                })
                
            except Exception as e:
                print(f"Error processing sample {i + 1}: {e}")
                print("Saving current progress and continuing...")
                continue
    
    # Calculate overall statistics
    total_windows = total_anomalous_windows + total_normal_windows
    actual_ratio = total_anomalous_windows / total_windows if total_windows > 0 else 0
    ratio_error = abs(actual_ratio - ANOMALY_RATIO)
    
    print(f"\n=== Dataset Statistics ===")
    print(f"Target anomaly ratio: {ANOMALY_RATIO:.3f}")
    print(f"Actual anomaly ratio: {actual_ratio:.3f}")
    print(f"Ratio error: {ratio_error:.3f} ({ratio_error / ANOMALY_RATIO * 100:.1f}%)")
    print(f"Total windows: {total_windows}")
    print(f"Anomalous windows: {total_anomalous_windows}")
    print(f"Normal windows: {total_normal_windows}")
    print(f"Average windows per sample: {total_windows / TOTAL_SERIES:.1f}")
    
    # Save metadata to separate file
    metadata = {
        'generation_info': {
            'timestamp': timestamp,
            'base_directory': base_dir,
            'series_directory': series_dir,
            'window_size_range': [MIN_WINDOW_SIZE, MAX_WINDOW_SIZE],
            'samples_per_series': SAMPLES_PER_SERIES,
            'total_samples': TOTAL_SERIES,
            'max_workers': MAX_WORKERS,
            'target_anomaly_ratio': ANOMALY_RATIO
        },
        'statistics': {
            'actual_anomaly_ratio': actual_ratio,
            'total_windows': total_windows,
            'anomalous_windows': total_anomalous_windows,
            'normal_windows': total_normal_windows
        },
        'file_structure': {
            'series_files_pattern': "series_XXXXXX.json",
            'total_series_files': TOTAL_SERIES,
            'metadata_file': "metadata.json",
            'progress_file': "progress.json"
        }
    }
    
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"Dataset saved to directory: {base_dir}")
    print(f"Series files saved in: {series_dir}")
    print(f"Total series files created: {TOTAL_SERIES}")
    print(f"Metadata saved to: {metadata_file}")
    
    # Clean up progress file after successful completion
    if os.path.exists(progress_file):
        os.remove(progress_file)
        print("Progress file cleaned up")

if __name__ == "__main__":
    main()