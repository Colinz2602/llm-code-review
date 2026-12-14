import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

base_url = os.environ["LLM_BASE_URL"]
model = os.environ["LLM_MODEL"]
client = OpenAI(base_url=base_url, api_key=os.getenv("LLM_API_KEY", "none"))

t0 = time.perf_counter()
resp = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": "Viết hàm Python is_prime(n) kèm 3 test assert.",
        }
    ],
    temperature=0,
    max_tokens=300,
)
dt = time.perf_counter() - t0

print(resp.choices[0].message.content)
print(
    f"\n[endpoint={base_url} | model={model} | {dt:.1f}s | {resp.usage.completion_tokens} tokens]"
)
