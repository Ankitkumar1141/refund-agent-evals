import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
NEMOTRON = "nvidia/nemotron-3.5-super-vl-120b-a12b"
GLM = "z-ai/glm-5.3-flash"
MODEL = os.getenv("NVIDIA_MODEL", "").strip() or NEMOTRON
ENDPOINT = "https://integrate.api.nvidia.com/v1"
TIMEOUT_SECONDS = 45


def chat_model(model_name=MODEL, *, timeout=TIMEOUT_SECONDS, retries=0):
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not key:
        raise ValueError("Set NVIDIA_API_KEY in .env using a key from https://build.nvidia.com/")
    options = {}
    if model_name == GLM:
        options = {
            "reasoning_effort": "low",
            "extra_body": {"chat_template_kwargs": {"clear_thinking": True}},
        }
    # A single refund can require five sequential model requests.
    return ChatOpenAI(
        model=model_name,
        api_key=key,
        base_url=ENDPOINT,
        temperature=0,
        timeout=timeout,
        max_retries=retries,
        use_responses_api=False,
        **options,
    )
