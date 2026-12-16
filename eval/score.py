# eval/score.py
# Cách dùng: python eval/score.py <file .eval_results.json> [--ks 1 5 10]
import argparse
import json

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Ước lượng không chệch pass@k: n = số mẫu, c = số mẫu đúng."""
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def is_pass(record: dict, split: str) -> bool:
    key = f"{split}_status"
    if key not in record:
        raise KeyError(
            f"Không thấy '{key}' trong record. Các key hiện có: {list(record.keys())}. "
            "Bản evalplus của bạn dùng định dạng khác, hãy sửa hàm is_pass cho khớp."
        )
    return record[key] == "pass"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", help="đường dẫn tới file *.eval_results.json")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    args = ap.parse_args()

    data = json.load(open(args.results))["eval"]  # {task_id: [record, record, ...]}
    n_tasks = len(data)
    n_samples = {len(v) for v in data.values()}
    print(f"Số bài: {n_tasks} | số mẫu mỗi bài: {sorted(n_samples)}")

    for split in ("base", "plus"):
        ns, cs = [], []
        for runs in data.values():
            ns.append(len(runs))
            cs.append(sum(is_pass(r, split) for r in runs))
        for k in args.ks:
            if min(ns) < k:
                print(f"{split:4s} pass@{k:<2d}: bỏ qua (có bài chỉ có {min(ns)} mẫu < k)")
                continue
            score = np.mean([pass_at_k(n, c, k) for n, c in zip(ns, cs, strict=True)]) * 100
            print(f"{split:4s} pass@{k:<2d}: {score:.1f}")


if __name__ == "__main__":
    main()
