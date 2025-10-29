import os
import json
from functools import lru_cache
from typing import Optional, Dict, Any
import unittest
import re
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # Example mirror, adjust if needed
os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
os.environ['CUDA_VISIBLE_DEVICES'] = "1"  # Assigns GPU device 1

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def convert_str_to_float(obj):
    if isinstance(obj, dict):
        return {k: convert_str_to_float(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_str_to_float(item) for item in obj]
    elif isinstance(obj, str):
        try:
            return float(obj)
        except ValueError:
            return obj  # 如果转换失败，保持原字符串
    else:
        return obj  # 对于非字符串类型（如 None、int、float），直接返回

def extract_json_from_fenced_block(response: str) -> dict:
    fence_pattern = re.compile(r"```json\s*\n(.*?)\n?```", re.DOTALL)
    match = fence_pattern.search(response)

    if match:
        json_block = match.group(1).strip()
    else:
        json_block = response.strip()

    obj_match = re.search(r"\{.*\}|$.*$", json_block, re.DOTALL)
    if not obj_match:
        raise ValueError(f"No JSON object found in the extracted block or response. Content: '{json_block}'")

    try:
        parsed_json = json.loads(obj_match.group(0))
        return convert_str_to_float(parsed_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to decode JSON: {e}. Content: '{obj_match.group(0)}'")


@lru_cache(maxsize=1)
def _load_llm_components():
    """Loads the LLM model, tokenizer, and base sampling parameters."""
    print("Loading LLM components...")
    try:
        llm = LLM(
            model="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            trust_remote_code=True,
            tensor_parallel_size=1,
            max_model_len=4096,
        )
        tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
        base_params = SamplingParams(
            temperature=0.5,
            top_p=0.95,
            max_tokens=1000,
            stop=['<｜begin of sentence｜>', '</s>', '```'],
        )
        print("LLM components loaded successfully.")
        return llm, tokenizer, base_params
    except Exception as e:
        print(f"Error loading LLM components: {e}")
        raise

def _generate_llm_response(prompt: str) -> str:
    """Generates a response from the LLM given a prompt."""
    llm, _, base_params = _load_llm_components()
    outputs = llm.generate([prompt], base_params)
    if outputs and outputs[0].outputs:
        return outputs[0].outputs[0].text
    else:
        print("Warning: LLM did not return expected output format.")
        return ""

def ask_meta_data(field: str, var_name: str, metadata: Optional[Dict] = None) -> Dict:
    """Asks the LLM to determine time series metadata (x and y units)."""
    prompt_template = (
        "You are a senior data analyst.\n\n"
        "**Input Data:**\n"
        "- Domain: {field}\n"
        "- Variable: {var_name}\n"
        "{metadata_block}\n\n"
        "**Task:**\n"
        "Determine the following metadata for this time series data:\n"
        "1. The time unit of the sampling interval (x-axis), e.g., 'minutes', 'hours', 'days'. Use metadata if available (e.g., '5min' implies 'minutes').\n"
        "2. The unit of the variable (y-axis), e.g., '°C', 'meters', 'pascals'.\n\n"
        "**Output Format:**\n"
        "Return *only* a valid JSON object in the following format, enclosed in ```json ... ```:\n"
        "{schema_example}\n\n"
        "**Important:**\n"
        "- Do not include any text before or after the JSON block."
    )
    schema_example = json.dumps({
        "unit of x axis": "(str)",
        "unit of y axis": "(str)"
    }, indent=2)
    metadata_block = f"- Metadata: {json.dumps(metadata, indent=2)}" if metadata else "- Metadata: Not provided"
    prompt = prompt_template.format(field=field, var_name=var_name, metadata_block=metadata_block,
                                    schema_example=schema_example)

    formatted_prompt = f"User: {prompt}\nAssistant: ```json\n"

    print(f"\n--- Asking Metadata for: {field} / {var_name} ---")
    raw_response = _generate_llm_response(prompt=formatted_prompt)
    print(f"Raw LLM Response (Metadata):\n{raw_response}")

    full_response_for_parsing = "```json\n" + raw_response
    if not raw_response.strip().endswith("```"):
        full_response_for_parsing += "\n```"

    try:
        extracted_json = extract_json_from_fenced_block(full_response_for_parsing)
        if "unit of x axis" not in extracted_json or "unit of y axis" not in extracted_json:
            print("Warning: LLM response for metadata missing expected keys.")
            extracted_json.setdefault("unit of x axis", None)
            extracted_json.setdefault("unit of y axis", None)
        return extracted_json
    except ValueError as e:
        print(f"Error processing metadata response: {e}")
        return {"unit of x axis": None, "unit of y axis": None}

def ask_period(field: str, var_name: str, x_unit: str, y_unit: str, metadata: Optional[Dict] = None) -> Dict:
    """Asks the LLM to analyze time series components: seasonality, trend, and noise."""
    prompt_template = (
        "You are a senior time series analyst.\n\n"
        "**Input Data:**\n"
        "- Domain: {field}\n"
        "- Variable: {var_name}\n"
        "- Time unit (x-axis): {x_unit}\n"
        "- Variable unit (y-axis): {y_unit}\n"
        "{metadata_block}\n\n"
        "**Task:**\n"
        "Analyze the time series based on domain knowledge and provided info. Select its components that are most plausible or likely to occur in such data:\n"
        "1.  **Possible Seasonality/Periodicity:**\n"
        "    - Identify periodic types (select single or multiple from List A).\n"
        "    - Estimate amplitude range (min/max) in {y_unit}\n"
        "    - Estimate period range (min/max) in {x_unit}\n"
        "    - If 'wavelet periodic fluctuation'(wavelet basis) is selected, specify applicable wavelet bases (select single or multiple from List B).\n"
        "2.  **Possible Trend:**\n"
        "    - Describe the overall long-term trend (select single or multiple from List C).\n"
        "    - Estimate the starting value range (min/max) in {y_unit} where the trend begins (if applicable).\n"
        "    - Estimate the trend's total amplitude/change range (min/max) in {y_unit} over the observed data duration.\n"
        "3.  **Possible Noise:**\n"
        "    - Characterize the noise level (select single or multiple from List D).\n\n"
        "**List A (Seasonality/Periodicity Types):**\n"
        "   - no periodic fluctuation\n"
        "   - sin periodic fluctuation\n"
        "   - square periodic fluctuation\n"
        "   - triangle periodic fluctuation\n"
        "   - wavelet periodic fluctuation\n\n"
        "**List B (Wavelet Types):**\n"
        "   - {wavelet_options}\n\n"
        "**List C (Trend Attributes):**\n"
        "   - increase\n"
        "   - decrease\n"
        "   - keep steady\n"
        "   - multiple changes (e.g., increase then decrease)\n"
        "**List D (Noise Levels):**\n"
        "   - almost no noise\n"
        "   - low noise\n"
        "   - moderate noise\n"
        "   - high noise\n\n"
        "**Output Format:**\n"
        "Return *only* a valid JSON object in the following format, enclosed in ```json ... ```:\n"
        "Template: {schema_example}\n\n"
        "**Important:**\n"
        "- Structure the output exactly as in the schema example.\n"
        "- Include the 'wavelet' field *only if* 'wavelet periodic fluctuation' is in seasonality 'attributes'.\n"
        "- Do not include any text before or after the JSON block.\n"
        "- Be inclusive in your selection, aiming to include as many plausible types as possible. \n"
    )

    schema_example = json.dumps({
        "seasonality": {
            "possible attributes": ["(choose multiple)"],
            "amplitude": {"min": "(float)", "max": "(float)"},
            "period": {"min": "(float)", "max": "(float)"},
            "wavelet": ["(single or multiple)"]
        },
        "trend": {
            "possible attributes": ["(single or multiple)"],
            "start": {"min": "(float)", "max": "(float)"},
            "amplitude": {"min": "(float)", "max": "(float)"}
        },
        "noise": {
            "possible attributes": ["(single or multiple)"]
        }
    }, indent=4)

    wavelet_types = [
        "db2", "db4", "sym2", "sym5",
        "coif1", "coif3", "haar",
        "bior1.3", "dmey"
    ]

    metadata_block = f"- Metadata: {json.dumps(metadata, indent=2)}" if metadata else "- Metadata: Not provided"

    prompt = prompt_template.format(
        field=field,
        var_name=var_name,
        x_unit=x_unit if x_unit else "unknown units",
        y_unit=y_unit if y_unit else "unknown units",
        metadata_block=metadata_block,
        schema_example=schema_example,
        wavelet_options="\n   - ".join(wavelet_types)
    )

    formatted_prompt = f"User: {prompt}\nAssistant: ```json\n"

    print(f"\n--- Asking Time Series Analysis for: {field} / {var_name} ---")
    raw_response = _generate_llm_response(prompt=formatted_prompt)
    print(f"Raw LLM Response (Analysis):\n{raw_response}")

    full_response_for_parsing = "```json\n" + raw_response
    if not raw_response.strip().endswith("```"):
        full_response_for_parsing += "\n```"

    default_result = {
        "seasonality": {
            "attributes": [],
            "amplitude": {"min": None, "max": None},
            "period": {"min": None, "max": None},
        },
        "trend": {
            "attributes": [],
            "start": {"min": None, "max": None},
            "amplitude": {"min": None, "max": None}
        },
        "noise": {
            "attributes": []
        }
    }

    try:
        raw_analysis_result = extract_json_from_fenced_block(full_response_for_parsing)
        seasonality_raw = raw_analysis_result.get("seasonality", {})
        seasonality_result = default_result["seasonality"].copy()
        seasonality_result["attributes"] = seasonality_raw.get("possible attributes", [])
        amp_raw = seasonality_raw.get("amplitude", {})
        seasonality_result["amplitude"] = {"min": amp_raw.get("min"), "max": amp_raw.get("max")}
        period_raw = seasonality_raw.get("period", {})
        seasonality_result["period"] = {"min": period_raw.get("min"), "max": period_raw.get("max")}
        if "wavelet periodic fluctuation" in seasonality_result["attributes"] and "wavelet" in seasonality_raw:
            seasonality_result["wavelet"] = seasonality_raw.get("wavelet", [])
        if not isinstance(seasonality_result["attributes"], list): seasonality_result["attributes"] = []
        if "wavelet" in seasonality_result and not isinstance(seasonality_result["wavelet"], list): seasonality_result["wavelet"] = []
        if not isinstance(seasonality_result["amplitude"], dict): seasonality_result["amplitude"] = {"min": None, "max": None}
        if not isinstance(seasonality_result["period"], dict): seasonality_result["period"] = {"min": None, "max": None}

        trend_raw = raw_analysis_result.get("trend", {})
        trend_result = default_result["trend"].copy()
        trend_result["attributes"] = trend_raw.get("possible attributes", [])
        start_raw = trend_raw.get("start", {})
        trend_result["start"] = {"min": start_raw.get("min"), "max": start_raw.get("max")}
        trend_amp_raw = trend_raw.get("amplitude", {})
        trend_result["amplitude"] = {"min": trend_amp_raw.get("min"), "max": trend_amp_raw.get("max")}
        if not isinstance(trend_result["attributes"], list): trend_result["attributes"] = []
        if not isinstance(trend_result["start"], dict): trend_result["start"] = {"min": None, "max": None}
        if not isinstance(trend_result["amplitude"], dict): trend_result["amplitude"] = {"min": None, "max": None}

        noise_raw = raw_analysis_result.get("noise", {})
        noise_result = default_result["noise"].copy()
        noise_result["attributes"] = noise_raw.get("possible attributes", [])
        if not isinstance(noise_result["attributes"], list): noise_result["attributes"] = []

        final_result = {
            "seasonality": seasonality_result,
            "trend": trend_result,
            "noise": noise_result
        }
        return final_result

    except (ValueError, json.JSONDecodeError) as e:
        print(f"Error processing time series analysis response: {e}")
        return default_result
    except Exception as e:
        print(f"Unexpected error processing analysis response: {e}")
        return default_result

anomaly_options = {
    "seasonal_anomalies": {
        "common": [
            "none", "waveform_inversion", "amplitude_scaling",
            "noise_injection", "frequency_change"
        ],
        "sin": [
            "waveform_change", "phase_shift", "add_harmonic", "remove_harmonic",
            "modify_harmonic_phase", "modify_harmonic_amp_mod",
            "modify_harmonic_mod_freq", "modify_harmonic_mod_phase"
        ],
        "square": [
            "pulse_shift", "pulse_width_modulation"
        ],
        "triangle": [
            "pulse_shift", "pulse_width_modulation"
        ],
        "wavelet": [
            "family_change", "scale_change", "shift_change",
            "amplitude_change", "add_wavelet", "remove_wavelet"
        ]
    },
    "change_anomalies": [
        "shake", "upward spike", "downward spike", "continuous upward spike",
        "continuous downward spike", "upward convex", "downward convex",
        "sudden increase", "sudden decrease", "rapid rise followed by slow decline",
        "slow rise followed by rapid decline", "rapid decline followed by slow rise",
        "slow decline followed by rapid rise", "decrease after upward spike",
        "increase after downward spike", "increase after upward spike",
        "decrease after downward spike", "wide upward spike", "wide downward spike"
    ]
}

def get_relevant_anomaly_options_for_prompt(seasonality_info: Optional[Dict]) -> tuple[list, list]:
    """
    Determines the relevant seasonal and change anomaly options based on detected seasonality.

    Returns:
        tuple: (relevant_seasonal_options, relevant_change_options)
    """
    relevant_seasonal = []
    all_change = anomaly_options["change_anomalies"]

    seasonal_attributes = []
    if seasonality_info and isinstance(seasonality_info.get("attributes"), list):
        seasonal_attributes = seasonality_info["attributes"]

    has_seasonality = any(attr != "no periodic fluctuation" for attr in seasonal_attributes)

    if not has_seasonality:
        relevant_seasonal = ["none"]
    else:
        relevant_seasonal.extend(anomaly_options["seasonal_anomalies"]["common"])
        if "sin periodic fluctuation" in seasonal_attributes:
            relevant_seasonal.extend(anomaly_options["seasonal_anomalies"]["sin"])
        if "square periodic fluctuation" in seasonal_attributes:
            relevant_seasonal.extend(anomaly_options["seasonal_anomalies"]["square"])
        if "triangle periodic fluctuation" in seasonal_attributes:
            relevant_seasonal.extend(anomaly_options["seasonal_anomalies"]["triangle"])
        if "wavelet periodic fluctuation" in seasonal_attributes:
            relevant_seasonal.extend(anomaly_options["seasonal_anomalies"]["wavelet"])
        relevant_seasonal = sorted(list(set(relevant_seasonal)))
        if "none" in relevant_seasonal:
            relevant_seasonal.remove("none")
            relevant_seasonal.insert(0, "none")

    return relevant_seasonal, all_change

def format_anomaly_lists_for_prompt(relevant_seasonal: list, relevant_change: list) -> str:
    """Helper function to format the relevant anomaly lists for the LLM prompt."""
    prompt_string = ""
    if relevant_seasonal:
        prompt_string += "**List S (Relevant Seasonal Anomaly Types for this context):**\n"
        formatted_list = "\n   - ".join(relevant_seasonal)
        prompt_string += f"   - {formatted_list}\n"
    else:
        prompt_string += "**List S (Seasonal Anomaly Types):**\n   - (No seasonality detected, so no seasonal anomalies expected)\n"

    if relevant_change:
        prompt_string += "**List C (Potential Change Anomaly Types):**\n"
        formatted_list = "\n   - ".join(relevant_change)
        prompt_string += f"   - {formatted_list}\n"

    return prompt_string.strip()

def ask_possible_anomalies(
    field: str,
    var_name: str,
    x_unit: str,
    y_unit: str,
    metadata: Optional[Dict],
    seasonality_info: Optional[Dict],
    trend_info: Optional[Dict],
    noise_info: Optional[Dict]
) -> Dict:
    """Asks the LLM to identify likely anomaly types based on time series characteristics, respecting constraints."""

    relevant_seasonal_opts, relevant_change_opts = get_relevant_anomaly_options_for_prompt(seasonality_info)
    anomaly_options_formatted = format_anomaly_lists_for_prompt(relevant_seasonal_opts, relevant_change_opts)
    has_seasonality = "no periodic fluctuation" not in (seasonality_info.get("attributes", []) if seasonality_info else []) and bool(seasonality_info)

    prompt_template = (
        "You are a senior time series analyst specializing in anomaly detection.\n\n"
        "**Input Time Series Characteristics:**\n"
        "- Domain: {field}\n"
        "- Variable: {var_name}\n"
        "- Time unit (x-axis): {x_unit}\n"
        "- Variable unit (y-axis): {y_unit}\n"
        "- Metadata: {metadata_json}\n"
        "- Determined Seasonality: {seasonality_json}\n"
        "- Determined Trend: {trend_json}\n"
        "- Determined Noise: {noise_json}\n\n"
        "**Task:**\n"
        "Based *only* on the provided time series characteristics and domain context, identify the types of anomalies that are most plausible or likely to occur in such data. Consider the following constraints:\n"
        "1.  **Seasonal Anomalies (List S):** These require the presence of seasonality. If 'no periodic fluctuation' was determined, suggest only 'none' or an empty list for seasonal anomalies. If seasonality *is* present, select *relevant* types from List S below, considering the *specific* seasonal attributes identified (e.g., 'sin' anomalies only if 'sin' seasonality was found, 'common' anomalies if *any* seasonality was found).\n"
        "2.  **Change Anomalies (List C):** General point anomalies or short-duration deviations. Select relevant types from List C based on the overall context (domain, trend, noise).\n\n"
        "**Available Anomaly Types (Filtered for Relevance):**\n"
        "{anomaly_options_formatted}\n\n"
        "**Output Format:**\n"
        "Return *only* a valid JSON object in the following format, enclosed in ```json ... ```. List only the *names* of the plausible anomaly types based on the constraints and context.\n"
        "An Example or template is: {schema_example}\n\n"
        "**Important:**\n"
        "- Adhere strictly to the constraints regarding seasonal anomalies.\n"
        "- Be inclusive in your selection, aiming to include as many plausible anomaly types as possible. \n"
        "- Ensure the output is *only* the JSON object within the ```json ... ``` block, with no additional text."
    )

    schema_example = json.dumps({
        "possible_seasonal_anomalies": ["amplitude_scaling", "phase_shift"],
        "possible_change_anomalies": ["upward spike", "sudden increase"]
    }, indent=4)

    metadata_json = json.dumps(metadata, indent=2) if metadata else "Not provided"
    seasonality_json = json.dumps(seasonality_info, indent=2) if seasonality_info else "Not determined"
    trend_json = json.dumps(trend_info, indent=2) if trend_info else "Not determined"
    noise_json = json.dumps(noise_info, indent=2) if noise_info else "Not determined"

    prompt = prompt_template.format(
        field=field,
        var_name=var_name,
        x_unit=x_unit if x_unit else "unknown units",
        y_unit=y_unit if y_unit else "unknown units",
        metadata_json=metadata_json,
        seasonality_json=seasonality_json,
        trend_json=trend_json,
        noise_json=noise_json,
        anomaly_options_formatted=anomaly_options_formatted,
        schema_example=schema_example
    )

    formatted_prompt = f"User: {prompt}\nAssistant: ```json\n"

    print(f"\n--- Asking Possible Anomalies (with constraints) for: {field} / {var_name} ---")
    raw_response = _generate_llm_response(prompt=formatted_prompt)
    print(f"Raw LLM Response (Anomalies):\n{raw_response}")

    full_response_for_parsing = "```json\n" + raw_response
    if not raw_response.strip().endswith("```"):
        full_response_for_parsing += "\n```"

    default_result = {
        "possible_seasonal_anomalies": [],
        "possible_change_anomalies": []
    }

    try:
        parsed_result = extract_json_from_fenced_block(full_response_for_parsing)
        seasonal_anomalies_raw = parsed_result.get("possible_seasonal_anomalies", [])
        change_anomalies_raw = parsed_result.get("possible_change_anomalies", [])

        if not isinstance(seasonal_anomalies_raw, list): seasonal_anomalies_raw = []
        if not isinstance(change_anomalies_raw, list): change_anomalies_raw = []

        valid_seasonal_set = set(relevant_seasonal_opts)
        if has_seasonality:
            seasonal_anomalies_filtered = [a for a in seasonal_anomalies_raw if a in valid_seasonal_set]
            if len(seasonal_anomalies_filtered) > 1 and "none" in seasonal_anomalies_filtered:
                seasonal_anomalies_filtered.remove("none")
        else:
            if "none" in seasonal_anomalies_raw and "none" in valid_seasonal_set:
                seasonal_anomalies_filtered = ["none"]
            else:
                seasonal_anomalies_filtered = []

        valid_change_set = set(relevant_change_opts)
        change_anomalies_filtered = [a for a in change_anomalies_raw if a in valid_change_set]

        return {
            "possible_seasonal_anomalies": seasonal_anomalies_filtered,
            "possible_change_anomalies": change_anomalies_filtered
        }

    except (ValueError, json.JSONDecodeError) as e:
        print(f"Error processing plausible anomalies response: {e}")
        print(f"Problematic content: {full_response_for_parsing}")
        return default_result
    except Exception as e_gen:
        print(f"Unexpected error processing plausible anomalies response: {e_gen}")
        return default_result

class TestTimeSeriesAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up class-level resources, including the validator prompt and test cases."""
        _load_llm_components()

        cls.validator_prompt = """You are a senior data validation expert.

        **Task:** Evaluate if the provided 'Analysis Result' (containing seasonality, trend, noise, and possible anomalies) for the given time series context is reasonable.

        **Context:**
        - Domain: {field}
        - Variable Name: {var_name}
        - Metadata: {metadata}

        **Analysis Result to Evaluate:**
        ```json
        {result}
        ```

        **Evaluation Criteria:**
        1.  **Overall Consistency:** Is the combination of seasonality, trend, noise, and suggested anomalies logical for the domain/variable? (e.g., daily temperature usually has seasonality, possible trend, noise, and specific anomalies like spikes).
        2.  **Seasonality:** Are the detected periodic patterns, amplitudes, periods, and wavelets (if any) plausible?
        3.  **Trend:** Is the described long-term trend (increase, decrease, steady, etc.), its starting value range, and its overall amplitude realistic for the context?
        4.  **Noise:** Is the characterized noise level appropriate for the data source (e.g., sensor data vs financial data)?
        5.  **Anomalies:** Are the suggested seasonal and change anomalies plausible given the determined seasonality, trend, and noise? 
        For each anomaly, is the associated event a plausible cause in this context? For instance: 
        - If there's no seasonality, seasonal anomalies should be absent. 
        - If there's a strong trend, certain change anomalies like 'sudden increase' might be less likely. 
        - The event should logically relate to the anomaly type and the data context (e.g., 'upward spike' caused by 'power surge' in sensor data is plausible)."
        6.  **Compatibility:** Are all components compatible with each other? (e.g., 'no discernible trend' fits poorly with large trend amplitude or certain anomalies).

        **Output Format:**
        Respond with *only* a valid JSON object in the format below, enclosed in ```json ... ```:
        ```json
        {{
            "is_valid": boolean,
            "confidence": float (0.0 to 1.0, representing certainty),
            "reasons": [string] (briefly explain the key factors for your decision, especially if invalid or low confidence)
        }}
        ```

        **Important:** Do not include any text before or after the JSON block. BE STRICT."""

        cls.test_cases = [
            {
                "name": "IoT Sensor Temperature Data (Hourly)",
                "params": {
                    "field": "IoT Environmental Sensors",
                    "var_name": "Outdoor Temperature",
                    "metadata": {"sampling_rate": "1hour", "location": "City Center Rooftop", "sensor_type": "DHT22"}
                }
            },
            {
                "name": "Financial Time Series (BTC/USD Daily)",
                "params": {
                    "field": "Cryptocurrency Markets",
                    "var_name": "BTC/USD Price",
                    "metadata": {"time_range": "2021-2024", "frequency": "Daily"}
                }
            },
            {
                "name": "Website Traffic (Weekly Pattern)",
                "params": {
                    "field": "Web Analytics",
                    "var_name": "Unique Visitors",
                    "metadata": {"granularity": "daily", "website_type": "E-commerce"}
                }
            },
            {
                "name": "Simulated Sine Wave Data",
                "params": {
                    "field": "Signal Processing Simulation",
                    "var_name": "Simulated Sine Wave (No Trend, Low Noise)",
                    "metadata": {"frequency": "0.1 Hz", "sampling_rate": "10 Hz", "amplitude": "5 units", "noise_level": "low", "trend": "none"}
                }
            },
            {
                "name": "ECG Data",
                "params": {
                    "field": "Medical",
                    "var_name": "Real ECG Data",
                    "metadata": {}
            }
            }
        ]

    def evaluate_with_llm(self, case: Dict, meta_data: Dict, full_result: Dict) -> bool:
        """Uses the LLM to validate the reasonableness of the generated analysis (seasonality, trend, noise, anomalies)."""
        print(f"\n--- Evaluating Result for: {case['name']} ---")

        validation_input = {
            "field": case['params']['field'],
            "var_name": case['params']['var_name'],
            "metadata": json.dumps(case['params'].get('metadata', {}), indent=2),
            "result": json.dumps(full_result, indent=2)
        }

        prompt = self.validator_prompt.format(**validation_input)
        formatted_prompt = f"User: {prompt}\nAssistant: ```json\n"

        raw_response = _generate_llm_response(formatted_prompt)
        print(f"Raw LLM Response (Validation):\n{raw_response}")

        full_response_for_parsing = "```json\n" + raw_response
        if not raw_response.strip().endswith("```"):
            full_response_for_parsing += "\n```"

        try:
            assessment = extract_json_from_fenced_block(full_response_for_parsing)
            is_valid = assessment.get('is_valid', False)
            confidence_raw = assessment.get('confidence')
            confidence = 0.0
            if isinstance(confidence_raw, (int, float)):
                confidence = float(confidence_raw)
            reasons = assessment.get('reasons', ["No reasons provided."])

            print(f"  LLM Validation - Valid: {is_valid}, Confidence: {confidence:.2f}, Reasons: {'; '.join(reasons)}")
            return is_valid and confidence >= 0.6
        except (ValueError, json.JSONDecodeError) as e:
            print(f"  LLM Validation Error: Failed to parse assessment JSON - {e}")
            return False
        except Exception as e:
            print(f"  LLM Validation Error: An unexpected error occurred - {e}")
            return False

    def execute_test_case(self, case: Dict):
        """Runs a single test case: gets metadata, gets analysis (seasonality, trend, noise), anomalies, and validates."""
        print(f"\n\033[93m===== Testing Case: {case['name']} =====\033[0m")
        start_time = time.time()

        # 1. Get Metadata
        meta_data = ask_meta_data(**case['params'])
        print(f"  Metadata Result: {json.dumps(meta_data)}")
        if meta_data.get('unit of x axis') is None or meta_data.get('unit of y axis') is None:
            print("\033[91m  Warning: Could not determine necessary units from metadata step.\033[0m")

        # 2. Get Time Series Analysis (Seasonality, Trend, Noise)
        analysis_result = ask_period(**case['params'],
                                     x_unit=meta_data.get('unit of x axis'),
                                     y_unit=meta_data.get('unit of y axis'))
        print(f"  Analysis Result: {json.dumps(analysis_result, indent=2)}")

        # 3. Get Possible Anomalies
        anomalies_result = ask_possible_anomalies(
            field=case['params']['field'],
            var_name=case['params']['var_name'],
            x_unit=meta_data.get('unit of x axis'),
            y_unit=meta_data.get('unit of y axis'),
            metadata=case['params'].get('metadata'),
            seasonality_info=analysis_result.get('seasonality'),
            trend_info=analysis_result.get('trend'),
            noise_info=analysis_result.get('noise')
        )
        print(f"  Possible Anomalies: {json.dumps(anomalies_result, indent=2)}")

        # 4. Combine Results for Validation
        combined_result = {
            "seasonality": analysis_result["seasonality"],
            "trend": analysis_result["trend"],
            "noise": analysis_result["noise"],
            "possible_anomalies": anomalies_result
        }

        # 5. Validate with LLM
        is_valid = self.evaluate_with_llm(case, meta_data, combined_result)

        end_time = time.time()
        print(f"  Case execution time: {end_time - start_time:.2f} seconds")

        self.assertTrue(is_valid, f"LLM validation failed for case: {case['name']}")
        print(f"\033[92m✓ Case '{case['name']}' dynamically validated.\033[0m")

    def test_all_cases(self):
        """Iterates through all defined test cases and executes them."""
        print("\n\033[1;36m======= Starting AI-Powered Validation Tests =======\033[0m")
        successes = 0
        failures = 0
        start_total_time = time.time()

        for i, case in enumerate(self.test_cases):
            try:
                with self.subTest(name=case['name']):
                    self.execute_test_case(case)
                    successes += 1
            except unittest.SkipTest:
                print(f"\033[94m- Skipping test: {case['name']}\033[0m")
            except Exception as e:
                failures += 1
                print(f"\033[91m✗ Test Case '{case['name']}' Failed: {str(e)}\033[0m")

        end_total_time = time.time()
        total_time = end_total_time - start_total_time
        print("\n\033[1;36m======= Test Summary =======\033[0m")
        print(f"\033[1mTotal Cases: {len(self.test_cases)}\033[0m")
        print(f"\033[92mSuccesses: {successes}\033[0m")
        print(f"\033[91mFailures: {failures}\033[0m")
        print(f"\033[1mTotal Execution Time: {total_time:.2f} seconds\033[0m")

        self.assertEqual(failures, 0, f"{failures} test cases failed.")

if __name__ == '__main__':
    unittest.main(verbosity=2)
