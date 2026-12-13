# serving/smoke_test.py
from openai import OpenAI

c = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # key bất kỳ
r = c.chat.completions.create(
    model="dsc-lite-iq2",
    messages=[{"role": "user", "content": "Write a Python function that reverses a linked list."}],
    temperature=0,
    max_tokens=400,
)
print(r.choices[0].message.content)
print(r.usage)
