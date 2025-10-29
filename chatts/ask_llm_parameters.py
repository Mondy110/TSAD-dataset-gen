import os
import json
from typing import Optional, Dict, Any

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

from transformers import AutoModelForCausalLM, AutoTokenizer


def ask_period(
        field: str,
        variable_name: str,
        metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Analyze time series periodicity features using Qwen2.5-7B-Instruct model.

    Args:
        field: Domain/field of the time series
        variable_name: Name of the time series variable
        metadata: Optional metadata for the time series

    Returns:
        Dictionary containing periodicity analysis results
    """
    # Model initialization
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        torch_dtype="auto",
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    # Prompt construction
    prompt_lines = [
        f"As a time series analysis expert, please analyze the periodicity features of:",
        f"Domain: {field}",
        f"Variable name: {variable_name}"
    ]

    if metadata:
        prompt_lines.append(f"Metadata: {json.dumps(metadata, ensure_ascii=False, indent=2)}")

    prompt_lines.extend([
        "\nBased on the provided information, analyze the periodicity features.",
        "Return results strictly in this JSON format:",
        json.dumps({
            "attributes": ["periodicity_types"],
            "amplitude": {"min": "value", "max": "value"},
            "period": {"min": "value", "max": "value"}
        }, indent=2),
        "\nAvailable periodicity types:",
        "- no periodic fluctuation",
        "- sin periodic fluctuation",
        "- square periodic fluctuation",
        "- triangle periodic fluctuation",
        "- wavelet periodic fluctuation",
        "\nReturn only JSON without additional text."
    ])

    prompt = "\n".join(prompt_lines)

    # Response generation
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=500,
        temperature=0.1,
        top_p=0.95,
        do_sample=True
    )
    raw_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Response processing
    def safe_json_parse(response: str) -> Dict[str, Any]:
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            return json.loads(response[start:end]) if start != -1 else {}
        except json.JSONDecodeError:
            return {}

    parsed_response = safe_json_parse(raw_response)

    return {
        "attributes": parsed_response.get("attributes", ["unable to determine"]),
        "amplitude": parsed_response.get("amplitude", {"min": None, "max": None}),
        "period": parsed_response.get("period", {"min": None, "max": None})
    }
