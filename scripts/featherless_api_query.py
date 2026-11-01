import os
import requests

model_id = "zai-org/GLM-5.3"

response = requests.get(
    "https://api.featherless.ai/v1/models",
    headers={
        "Authorization": f"Bearer {os.environ['FEATHERLESS_API_KEY']}"
    },
    params={"q": model_id},
    timeout=30,
)
response.raise_for_status()

models = response.json()["data"]

for model in models:
    if model["id"] == model_id:
        print("Context length:", model["context_length"])
        print("Max output tokens:", model["max_completion_tokens"])