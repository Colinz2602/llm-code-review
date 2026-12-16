import argparse
import json
import math
import statistics
import time
from pathlib import Path

from rag.retriever import Retriever

MODES = ["bm25", "hybrid_ast"]


def load_samples(path):
    with open(path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    if not samples:
        raise ValueError("Evaluation dataset is empty")

    for sample in samples:
        if not sample.get("query"):
            raise ValueError("Missing query")

        if not (sample.get("expected_id") or sample.get("expected_function")):
            raise ValueError("Missing expected target")

    return samples


def is_match(result, sample):
    if sample.get("expected_id"):
        return result["id"] == sample["expected_id"]

    meta = result["metadata"]

    function_name = meta.get("function_name", meta.get("name", ""))

    return function_name == sample["expected_function"]


def evaluate(retriever, samples, mode, top_k=5):
    hits = 0
    latencies = []
    details = []

    # Warm-up: không tính vào latency
    for sample in samples[:3]:
        retriever.retrieve(query=sample["query"], top_k=top_k, mode=mode)

    print(f"\nEvaluating: {mode}")

    for i, sample in enumerate(samples, start=1):
        query = sample["query"]

        start = time.perf_counter()

        results = retriever.retrieve(query=query, top_k=top_k, mode=mode)

        elapsed_ms = (time.perf_counter() - start) * 1000

        hit = any(is_match(result, sample) for result in results[:top_k])

        hits += int(hit)
        latencies.append(elapsed_ms)

        details.append(
            {
                "id": sample.get("id", i),
                "query": query,
                "expected": (sample.get("expected_id") or sample.get("expected_function")),
                "hit": hit,
                "latency_ms": round(elapsed_ms, 2),
                "retrieved_ids": [result["id"] for result in results],
            }
        )

        status = "HIT" if hit else "MISS"

        print(f"[{i:02d}/{len(samples)}] {status} | {elapsed_ms:.2f} ms | {query}")

    sorted_latencies = sorted(latencies)

    p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1

    return {
        "mode": mode,
        "num_queries": len(samples),
        "hits": hits,
        "misses": len(samples) - hits,
        f"recall_at_{top_k}": round(hits / len(samples), 4),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(sorted_latencies[p95_index], 2),
        "max_latency_ms": round(max(latencies), 2),
        "under_1s": max(latencies) < 1000,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--repo", default="demo")

    parser.add_argument("--dataset", default="data/rag_eval.jsonl")

    parser.add_argument("--output", default="results/rag_ablation.json")

    parser.add_argument("--top-k", type=int, default=5)

    parser.add_argument(
        "--modes", nargs="+", choices=["bm25", "semantic", "hybrid", "hybrid_ast"], default=MODES
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be greater than 0")

    samples = load_samples(args.dataset)

    print("Loading retriever...")
    retriever = Retriever(repo=args.repo)

    print(f"Repository: {args.repo}")
    print(f"Device: {retriever.device}")
    print(f"Indexed chunks: {len(retriever.ids)}")
    print(f"Evaluation queries: {len(samples)}")

    # Kiểm tra ground truth có trong index
    for sample in samples:
        expected_id = sample.get("expected_id")
        expected_function = sample.get("expected_function")

        if expected_id:
            if expected_id not in retriever.metadata_map:
                raise ValueError(f"Unknown chunk ID: {expected_id}")
        elif expected_function not in retriever.function_map:
            raise ValueError(f"Unknown function: {expected_function}")
        elif len(retriever.function_map[expected_function]) > 1:
            raise ValueError(f"Ambiguous function: {expected_function}. Use expected_id instead.")

    report = {
        "repo": args.repo,
        "device": retriever.device,
        "num_chunks": len(retriever.ids),
        "num_queries": len(samples),
        "top_k": args.top_k,
        "results": {},
    }

    recall_key = f"recall_at_{args.top_k}"

    for mode in args.modes:
        report["results"][mode] = evaluate(
            retriever=retriever, samples=samples, mode=mode, top_k=args.top_k
        )

    if all(mode in report["results"] for mode in ["bm25", "hybrid_ast"]):
        baseline = report["results"]["bm25"]
        hybrid = report["results"]["hybrid_ast"]

        report["comparison"] = {
            "recall_gain_pp": round((hybrid[recall_key] - baseline[recall_key]) * 100, 2),
            "latency_overhead_ms": round(hybrid["avg_latency_ms"] - baseline["avg_latency_ms"], 2),
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("RAG ABLATION RESULTS")
    print("=" * 75)

    print(
        f"{'Mode':<15}"
        f"{'Recall@' + str(args.top_k):<12}"
        f"{'Avg(ms)':<12}"
        f"{'P95(ms)':<12}"
        f"{'Max(ms)':<12}"
        f"{'<1s':<6}"
    )

    for mode, result in report["results"].items():
        status = "PASS" if result["under_1s"] else "FAIL"

        print(
            f"{mode:<15}"
            f"{result[recall_key]:<12.4f}"
            f"{result['avg_latency_ms']:<12.2f}"
            f"{result['p95_latency_ms']:<12.2f}"
            f"{result['max_latency_ms']:<12.2f}"
            f"{status:<6}"
        )

    if "comparison" in report:
        gain = report["comparison"]["recall_gain_pp"]
        print(f"\nRecall improvement: {gain:+.2f} pp")

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
