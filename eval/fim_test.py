# eval/fim_eval.py
import argparse
import ast
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from evalplus.data import get_human_eval_plus
from openai import OpenAI
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["vllm", "ollama"], required=True)
ap.add_argument("--base-url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--cases", type=int, default=40)
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--cache", default="")
ap.add_argument("--reuse", action="store_true", help="dùng lại output đã lưu, không gọi model")
args = ap.parse_args()

# ---------- token FIM lấy từ tokenizer ----------
tok = AutoTokenizer.from_pretrained(
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct", trust_remote_code=True
)
fim = [t for t in tok.get_vocab() if "fim" in t]
B = next(t for t in fim if "begin" in t)
H = next(t for t in fim if "hole" in t)
E = next(t for t in fim if "end" in t)
EOS = tok.eos_token

client = (
    OpenAI(base_url=args.base_url, api_key=os.getenv("LLM_API_KEY", "sk-dummy"))
    if args.mode == "vllm"
    else None
)


def raw_complete(prompt):
    if args.mode == "vllm":
        r = client.completions.create(
            model=args.model, prompt=prompt, max_tokens=args.max_tokens, temperature=0, stop=[EOS]
        )
        return r.choices[0].text
    r = requests.post(
        f"{args.base_url}/api/generate",
        json={
            "model": args.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": {"num_predict": args.max_tokens, "temperature": 0, "stop": [EOS]},
        },
        timeout=300,
    )
    return r.json()["response"]


# ---------- tạo ca test: khoét 1 dòng giữa lời giải mẫu ----------
probs = get_human_eval_plus()
cases = []
for tid, p in probs.items():
    lines = p["canonical_solution"].rstrip("\n").split("\n")
    body = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(body) < 4:
        continue
    k = body[len(body) // 2]
    pre = p["prompt"] + "\n".join(lines[:k]) + ("\n" if k else "")
    suf = "\n" + "\n".join(lines[k + 1 :])
    cases.append(
        dict(
            tid=tid,
            pre=pre,
            truth=lines[k],
            suf=suf,
            entry=p["entry_point"],
            inputs=p["base_input"][:50],
            canon=p["prompt"] + p["canonical_solution"],
        )
    )
cases = cases[: args.cases]

# ---------- sinh gợi ý (một lần) ----------
cache = Path(args.cache or f"runs/fim/{args.model.replace('/', '_')}.json")
cache.parent.mkdir(parents=True, exist_ok=True)
if args.reuse and cache.exists():
    gen = json.loads(cache.read_text())
else:
    gen = {}
    for i, c in enumerate(cases, 1):
        t0 = time.time()
        try:
            out = raw_complete(f"{B}{c['pre']}{H}{c['suf']}{E}")
        except Exception as ex:
            out = ""
            print("lỗi gọi model:", ex)
        gen[c["tid"]] = {"pred": out, "sec": time.time() - t0}
        print(f"  [{i}/{len(cases)}] {c['tid']}  {gen[c['tid']]['sec']:.1f}s", flush=True)
    cache.write_text(json.dumps(gen, ensure_ascii=False, indent=1))

# ---------- chạy code trong tiến trình con có timeout ----------
RUNNER = r"""
import sys, pickle, copy
code, entry, inputs = pickle.load(open(sys.argv[1], "rb"))
out = []
try:
    g = {}
    exec(code, g)
    fn = g[entry]
    for inp in inputs:
        try:
            out.append(("ok", fn(*copy.deepcopy(inp))))
        except BaseException as e:
            out.append(("exc", type(e).__name__))
except BaseException as e:
    out = [("load_error", type(e).__name__)]
try:
    pickle.dump(out, open(sys.argv[2], "wb"))
except BaseException:
    pickle.dump([("unpicklable", "")], open(sys.argv[2], "wb"))
"""
tmp = Path(tempfile.mkdtemp())
(tmp / "runner.py").write_text(RUNNER)


def run_code(code, entry, inputs, timeout=10):
    fin, fout = tmp / "in.pkl", tmp / "out.pkl"
    fin.write_bytes(pickle.dumps((code, entry, inputs)))
    if fout.exists():
        fout.unlink()
    try:
        subprocess.run(
            [sys.executable, str(tmp / "runner.py"), str(fin), str(fout)],
            timeout=timeout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return pickle.loads(fout.read_bytes())
    except Exception:
        return None


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) or (a != a and b != b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def passes(code, c, ref):
    res = run_code(code, c["entry"], c["inputs"])
    if res is None or len(res) != len(ref):
        return False
    for r, f in zip(res, ref, strict=True):
        if r[0] != "ok" or f[0] != "ok" or not same(r[1], f[1]):
            return False
    return True


print("\nTính kết quả tham chiếu từ lời giải mẫu ...")
for c in cases:
    c["ref"] = run_code(c["canon"], c["entry"], c["inputs"])


# ---------- các cách hậu xử lý (offline, không gọi model) ----------
def trim_overlap(p, suf):
    first = next((ln.strip() for ln in suf.split("\n") if ln.strip()), "")
    if not first:
        return p
    out = []
    for line in p.split("\n"):
        if line.strip() == first:
            break
        out.append(line)
    return "\n".join(out)


def stop_blank(p, suf):
    out = []
    for line in p.split("\n"):
        if not line.strip():
            if out:
                break
            continue
        out.append(line)
    return "\n".join(out)


VARIANTS = {
    "rỗng (mốc sàn)": lambda p, s: "",
    "thô": lambda p, s: p,
    "dòng đầu": lambda p, s: p.split("\n")[0],
    "cắt tại dòng trống": lambda p, s: stop_blank(p, s),
    "cắt trùng suffix": lambda p, s: trim_overlap(p, s),
    "trùng suffix+≤3 dòng": lambda p, s: "\n".join(trim_overlap(p, s).split("\n")[:3]),
}

print(f"\n=== Kết quả ({len(cases)} ca, chạy test thật) ===")
best, best_pass = None, -1
details = {}
for name, fn in VARIANTS.items():
    ok = valid = 0
    details[name] = {}
    for c in cases:
        pred = fn(gen[c["tid"]]["pred"], c["suf"]).rstrip("\n")
        code = c["pre"] + pred + c["suf"]
        try:
            ast.parse(code)
            valid += 1
        except SyntaxError:
            pass
        good = passes(code, c, c["ref"])
        ok += good
        details[name][c["tid"]] = (good, pred)
    print(f"{name:24s} pass {ok:2d}/{len(cases)} | parse được {valid:2d}/{len(cases)}")
    if not name.startswith("rỗng") and ok > best_pass:
        best, best_pass = name, ok

secs = sorted(g["sec"] for g in gen.values())
print(f"\nĐộ trễ/request: trung vị {secs[len(secs) // 2]:.1f}s | lớn nhất {secs[-1]:.1f}s")
print(f"Số ca model trả rỗng: {sum(1 for g in gen.values() if not g['pred'].strip())}")

print(f"\n=== Các ca FAIL của cách tốt nhất: '{best}' ===")
for c in cases:
    good, pred = details[best][c["tid"]]
    if not good:
        print(f"\n[{c['tid']}]\n  đáp án : {c['truth'].strip()!r}\n  model  : {pred!r}")
