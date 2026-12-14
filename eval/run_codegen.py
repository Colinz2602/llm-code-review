# eval/run_codegen.py
import argparse
import concurrent.futures as cf
import json
import os
import re
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from openai import OpenAI

PROMPTS = {
    "v1": (
        "Please provide a self-contained Python script that solves the following "
        "problem in a markdown code block:\n```python\n{prompt}\n```\n"
    ),
}
FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
EXTRACTOR_VERSION = (
    # [FIX] ghi vào báo cáo, không đổi giữa các lần chạy
    "v2-last-block+prompt-imports"
)


def extract_code(text: str, entry_point: str) -> str:
    blocks = FENCE.findall(text)
    # [FIX] duyệt từ block CUỐI về đầu: block cuối thường là đáp án model muốn nộp
    for b in reversed(blocks):
        if re.search(rf"def\s+{re.escape(entry_point)}\b", b):
            return b
    if blocks:
        return blocks[-1]
    return text  # model không dùng markdown


# [FIX] lấy các dòng import ở cấp cao nhất (không thụt lề) từ đề bài
def prompt_imports(prompt: str) -> str:
    return "\n".join(
        line for line in prompt.splitlines() if re.match(r"(from\s+\S+\s+import|import)\s", line)
    )


def build_solution(raw: str, problem: dict) -> str:
    code = extract_code(raw, problem["entry_point"])
    imports = prompt_imports(problem["prompt"])
    return f"{imports}\n\n{code}" if imports else code


def generate(client, args, prompt):
    outs, tries = [], 0
    while len(outs) < args.n and tries < args.n + 5:
        k = args.n - len(outs)
        r = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            n=k,
            seed=args.seed,
        )
        outs += [c.message.content or "" for c in r.choices]
        tries += 1  # Ollama có thể bỏ qua n>1 -> vòng lặp tự bù
    return outs[: args.n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", choices=["humaneval", "mbpp"], required=True)
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy K bài đầu để test nhanh")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=os.getenv("LLM_API_KEY", "sk-dummy"))
    probs = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
    items = list(probs.items())[: args.limit or None]
    tpl = PROMPTS[args.prompt_version]

    def work(item):
        tid, p = item
        raws = generate(client, args, tpl.format(prompt=p["prompt"].strip()))
        return [{"task_id": tid, "solution": build_solution(r, p), "raw": r} for r in raws]  # [FIX]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with (
        cf.ThreadPoolExecutor(args.workers) as ex,
        open(args.out, "w") as f,
        open(args.out + ".raw", "w") as fr,
    ):
        for rows in ex.map(work, items):
            for r in rows:
                f.write(json.dumps({"task_id": r["task_id"], "solution": r["solution"]}) + "\n")
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")

    # [FIX] lưu cấu hình chạy để tái lập và log lên W&B/MLflow sau này
    meta = {**vars(args), "extractor": EXTRACTOR_VERSION}
    Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("done ->", args.out)


if __name__ == "__main__":
    main()
