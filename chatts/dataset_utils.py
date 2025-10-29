#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset management utilities
"""

import os
import json
import shutil
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import argparse

def list_datasets(base_path: str = ".") -> List[str]:
    """List all available datasets in the current directory"""
    datasets = []
    for item in os.listdir(base_path):
        if item.startswith("anomaly_llava_dataset_") and os.path.isdir(os.path.join(base_path, item)):
            datasets.append(item)
    return sorted(datasets)

def get_dataset_info(dataset_dir: str) -> Optional[Dict[str, Any]]:
    """Get basic information about a dataset"""
    metadata_file = os.path.join(dataset_dir, "metadata.json")
    if not os.path.exists(metadata_file):
        return None
    
    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        series_dir = os.path.join(dataset_dir, "series")
        series_count = 0
        if os.path.exists(series_dir):
            series_files = [f for f in os.listdir(series_dir) if f.startswith("series_") and f.endswith(".json")]
            series_count = len(series_files)
        
        return {
            "directory": dataset_dir,
            "timestamp": metadata.get("generation_info", {}).get("timestamp", "Unknown"),
            "total_samples": metadata.get("generation_info", {}).get("total_samples", 0),
            "actual_series_files": series_count,
            "total_windows": metadata.get("statistics", {}).get("total_windows", 0),
            "anomaly_ratio": metadata.get("statistics", {}).get("actual_anomaly_ratio", 0),
            "complete": series_count == metadata.get("generation_info", {}).get("total_samples", 0)
        }
    except Exception as e:
        print(f"Error reading metadata for {dataset_dir}: {e}")
        return None

def validate_dataset(dataset_dir: str) -> Dict[str, Any]:
    """Validate dataset integrity"""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "statistics": {}
    }
    
    # Check directory structure
    if not os.path.exists(dataset_dir):
        results["valid"] = False
        results["errors"].append(f"Dataset directory does not exist: {dataset_dir}")
        return results
    
    # Check metadata file
    metadata_file = os.path.join(dataset_dir, "metadata.json")
    if not os.path.exists(metadata_file):
        results["valid"] = False
        results["errors"].append("Metadata file missing")
        return results
    
    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:
        results["valid"] = False
        results["errors"].append(f"Cannot read metadata file: {e}")
        return results
    
    # Check series directory
    series_dir = os.path.join(dataset_dir, "series")
    if not os.path.exists(series_dir):
        results["valid"] = False
        results["errors"].append("Series directory missing")
        return results
    
    # Check series files
    series_files = [f for f in os.listdir(series_dir) if f.startswith("series_") and f.endswith(".json")]
    expected_count = metadata.get("generation_info", {}).get("total_samples", 0)
    
    if len(series_files) != expected_count:
        results["warnings"].append(f"Expected {expected_count} series files, found {len(series_files)}")
    
    # Validate each series file
    corrupted_files = []
    sample_ids = set()
    
    print(f"Validating {len(series_files)} series files...")
    for filename in tqdm(series_files, desc="Validating files"):
        filepath = os.path.join(series_dir, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                sample = json.load(f)
            
            # Check required fields
            if "sample_id" not in sample:
                corrupted_files.append(f"{filename}: missing sample_id")
            elif sample["sample_id"] in sample_ids:
                corrupted_files.append(f"{filename}: duplicate sample_id {sample['sample_id']}")
            else:
                sample_ids.add(sample["sample_id"])
            
            if "windows" not in sample:
                corrupted_files.append(f"{filename}: missing windows")
            elif not isinstance(sample["windows"], list):
                corrupted_files.append(f"{filename}: windows is not a list")
                
        except Exception as e:
            corrupted_files.append(f"{filename}: {e}")
    
    if corrupted_files:
        results["valid"] = False
        results["errors"].extend(corrupted_files)
    
    results["statistics"] = {
        "total_files": len(series_files),
        "expected_files": expected_count,
        "corrupted_files": len(corrupted_files),
        "unique_sample_ids": len(sample_ids)
    }
    
    return results

def merge_datasets(source_dirs: List[str], output_dir: str) -> bool:
    """Merge multiple datasets into one"""
    print(f"Merging {len(source_dirs)} datasets into {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    output_series_dir = os.path.join(output_dir, "series")
    os.makedirs(output_series_dir, exist_ok=True)
    
    merged_metadata = {
        "generation_info": {
            "merged_from": source_dirs,
            "total_samples": 0,
            "merge_timestamp": None
        },
        "statistics": {
            "total_windows": 0,
            "anomalous_windows": 0,
            "normal_windows": 0,
            "actual_anomaly_ratio": 0
        }
    }
    
    current_id = 0
    total_windows = 0
    total_anomalous = 0
    total_normal = 0
    
    for source_dir in source_dirs:
        print(f"Processing {source_dir}...")
        series_dir = os.path.join(source_dir, "series")
        
        if not os.path.exists(series_dir):
            print(f"Warning: Series directory not found in {source_dir}")
            continue
        
        series_files = [f for f in os.listdir(series_dir) if f.startswith("series_") and f.endswith(".json")]
        series_files.sort()
        
        for filename in tqdm(series_files, desc=f"Copying from {source_dir}"):
            source_path = os.path.join(series_dir, filename)
            
            try:
                with open(source_path, "r", encoding="utf-8") as f:
                    sample = json.load(f)
                
                # Update sample ID
                sample["sample_id"] = current_id
                
                # Count windows
                for window in sample.get("windows", []):
                    total_windows += 1
                    if window.get("has_anomaly", False):
                        total_anomalous += 1
                    else:
                        total_normal += 1
                
                # Save to output directory
                output_filename = f"series_{current_id:06d}.json"
                output_path = os.path.join(output_series_dir, output_filename)
                
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(sample, f, indent=2, ensure_ascii=False)
                
                current_id += 1
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
    
    # Update merged metadata
    merged_metadata["generation_info"]["total_samples"] = current_id
    merged_metadata["statistics"]["total_windows"] = total_windows
    merged_metadata["statistics"]["anomalous_windows"] = total_anomalous
    merged_metadata["statistics"]["normal_windows"] = total_normal
    merged_metadata["statistics"]["actual_anomaly_ratio"] = total_anomalous / total_windows if total_windows > 0 else 0
    
    # Save metadata
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(merged_metadata, f, indent=2, ensure_ascii=False)
    
    print(f"Merge completed: {current_id} samples, {total_windows} windows")
    return True

def main():
    parser = argparse.ArgumentParser(description="Dataset management utilities")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # List command
    list_parser = subparsers.add_parser("list", help="List available datasets")
    list_parser.add_argument("--path", "-p", default=".", help="Base path to search for datasets")
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show dataset information")
    info_parser.add_argument("dataset", help="Dataset directory name")
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate dataset integrity")
    validate_parser.add_argument("dataset", help="Dataset directory name")
    
    # Merge command
    merge_parser = subparsers.add_parser("merge", help="Merge multiple datasets")
    merge_parser.add_argument("output", help="Output directory")
    merge_parser.add_argument("sources", nargs="+", help="Source dataset directories")
    
    args = parser.parse_args()
    
    if args.command == "list":
        datasets = list_datasets(args.path)
        if datasets:
            print(f"Found {len(datasets)} datasets:")
            for dataset in datasets:
                info = get_dataset_info(dataset)
                if info:
                    status = "✓ Complete" if info["complete"] else "⚠ Incomplete"
                    print(f"  {dataset} - {info['timestamp']} - {info['actual_series_files']}/{info['total_samples']} files {status}")
                else:
                    print(f"  {dataset} - No metadata available")
        else:
            print("No datasets found")
    
    elif args.command == "info":
        info = get_dataset_info(args.dataset)
        if info:
            print(f"Dataset: {info['directory']}")
            print(f"Timestamp: {info['timestamp']}")
            print(f"Total samples: {info['total_samples']}")
            print(f"Series files: {info['actual_series_files']}")
            print(f"Total windows: {info['total_windows']}")
            print(f"Anomaly ratio: {info['anomaly_ratio']:.3f}")
            print(f"Complete: {'Yes' if info['complete'] else 'No'}")
        else:
            print(f"Dataset not found or invalid: {args.dataset}")
    
    elif args.command == "validate":
        results = validate_dataset(args.dataset)
        if results["valid"]:
            print("✓ Dataset is valid")
        else:
            print("✗ Dataset validation failed")
            for error in results["errors"]:
                print(f"  Error: {error}")
        
        for warning in results["warnings"]:
            print(f"  Warning: {warning}")
        
        if results["statistics"]:
            stats = results["statistics"]
            print(f"\nStatistics:")
            print(f"  Files: {stats['total_files']}/{stats['expected_files']}")
            print(f"  Corrupted: {stats['corrupted_files']}")
            print(f"  Unique IDs: {stats['unique_sample_ids']}")
    
    elif args.command == "merge":
        success = merge_datasets(args.sources, args.output)
        if success:
            print("Merge completed successfully")
        else:
            print("Merge failed")
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main() 