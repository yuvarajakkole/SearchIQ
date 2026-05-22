"""
Benchmark runner for SearchIQ — tests 3 model configurations on a query dataset.
Usage: python scripts/benchmark.py --queries data/benchmark_queries.jsonl
"""
import argparse
import json
import time
import requests
import pandas as pd
from pathlib import Path

CONFIGS = [
    {"name": "baseline_keyword", "rerank": False, "top_k": 10},
    {"name": "dense_only",       "rerank": False, "top_k": 10},
    {"name": "dense_rerank",     "rerank": True,  "top_k": 10},
]

def run_benchmark(queries_path: str, api_url: str = "http://localhost:8000"):
    queries = []
    with open(queries_path) as f:
        for line in f:
            queries.append(json.loads(line))

    results = []
    for config in CONFIGS:
        print(f"\n=== Config: {config['name']} ===")
        latencies, relevances = [], []
        for q in queries[:1000]:  # sample 1k for speed
            start = time.perf_counter()
            r = requests.post(f"{api_url}/api/search", json={
                "query": q["query"],
                "top_k": config["top_k"],
                "rerank": config["rerank"],
            })
            latencies.append((time.perf_counter() - start) * 1000)
            hits = r.json().get("results", [])
            relevant = sum(1 for h in hits if h.get("doc_id") in q.get("relevant_ids", []))
            relevances.append(relevant / len(q.get("relevant_ids", [1])))

        df = pd.DataFrame({"latency_ms": latencies, "relevance": relevances})
        p95 = df["latency_ms"].quantile(0.95)
        avg_rel = df["relevance"].mean()
        print(f"P95 latency: {p95:.1f}ms | Avg relevance: {avg_rel:.3f}")
        results.append({"config": config["name"], "p95_latency_ms": p95, "avg_relevance": avg_rel})

    pd.DataFrame(results).to_csv("benchmark_results.csv", index=False)
    print("\nResults saved to benchmark_results.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True)
    parser.add_argument("--api-url", default="http://localhost:8000")
    args = parser.parse_args()
    run_benchmark(args.queries, args.api_url)
