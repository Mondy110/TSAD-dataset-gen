import json
import random
from llm_ts_analyzer import ask_meta_data, ask_period, ask_possible_anomalies

# Define a list of (field, variable) pairs without predefined seasonality types
domain_variable_pairs = [
    ("Environmental Monitoring", "Outdoor Temperature"),
    ("Industrial Automation", "Machine On/Off State"),
    ("Traffic Monitoring", "Vehicle Count per Hour"),
    ("Financial Markets", "Stock Price"),
    ("Sensor Networks", "Random Noise"),
    ("Healthcare", "Heart Rate"),
    ("Healthcare", "ECG Data"),
    ("Healthcare", "EEG Data"),
    # ("Retail", "Daily Sales"),
    # ("Meteorology", "Humidity Level"),
    # ("Energy", "Electricity Consumption"),
    # ("Social Media", "Daily Active Users")
]


# Initialize synthetic data structure
synthetic_data = {
    "category": "Synthetic",
    "metrics": [],
    "cluster": {},
    "attributes": {}
}

metric_id = 1

if __name__ == '__main__':
    for domain, variable in domain_variable_pairs:
        # Step 1: Get metadata (units) from LLM
        meta_data = ask_meta_data(field=domain, var_name=variable, metadata=None)
        x_unit = meta_data.get('unit of x axis', 'unknown')  # Default to minutes if not provided
        y_unit = meta_data.get('unit of y axis', 'unknown')

        # Step 2: Get time series analysis (seasonality, trend, noise) from LLM
        analysis = ask_period(field=domain, var_name=variable, x_unit=x_unit, y_unit=y_unit, metadata=None)
        seasonality = analysis['seasonality']
        trend = analysis['trend']
        noise = analysis['noise']
        # trend['attributes'] = trend.pop('possible attributes')
        # noise['attributes'] = noise.pop('possible attributes')
        # Step 3: Get plausible anomalies from LLM
        anomalies = ask_possible_anomalies(
            field=domain,
            var_name=variable,
            x_unit=x_unit,
            y_unit=y_unit,
            metadata=None,
            seasonality_info=seasonality,
            trend_info=trend,
            noise_info=noise
        )
        seasonal_anomalies = anomalies['possible_seasonal_anomalies']
        change_anomalies = anomalies['possible_change_anomalies']

        # Determine cluster key based on LLM-suggested seasonality
        seasonality_attributes = seasonality['attributes']
        if not seasonality_attributes:
            cluster_key = "no periodic fluctuation"
        else:
            cluster_key = seasonality_attributes[0]  # Use the first suggested seasonality type

        # Step 4: Generate a single metric per (domain, variable) pair
        metric_name = f"Synthetic_{variable.replace(' ', '_')}"
        metric_id += 1

        # Select one change anomaly randomly
        selected_change = random.choice(change_anomalies) if change_anomalies else "none"

        # Construct attributes with all LLM-provided information
        attributes = {
            "domain": domain,
            "variable": variable,
            "time_unit": x_unit,
            "value_unit": y_unit,
            "meta_data": meta_data,  # Include full metadata from LLM
            "seasonal": {
                "attributes": seasonality_attributes,
                "amplitude": seasonality['amplitude'],
                "period": seasonality['period'],
                "wavelets": seasonality.get('wavelet', []),  # Include only if wavelet type
                "seasonal_anomalies": seasonal_anomalies  # List all plausible seasonal anomalies
            },
            "trend": trend,
            "noise": noise,
            "change": {
                "attributes": [selected_change] if selected_change != "none" else [],
                "amplitude": {"min": 0, "max": 10}  # Placeholder range
            }
        }

        # Add metric to synthetic data
        synthetic_data["attributes"][metric_name] = attributes
        synthetic_data["metrics"].append(metric_name)

        # Organize into cluster based on primary seasonality type
        synthetic_data["cluster"].setdefault(cluster_key, {}).setdefault("metrics", []).append(metric_name)

    # Save to real_synthetic.json
    with open('real_synthetic.json', 'w', encoding='utf-8') as f:
        json.dump([synthetic_data], f, ensure_ascii=False, indent=4)

    print("real_synthetic.json has been generated with LLM-enhanced realistic attributes.")
