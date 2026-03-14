"""
evaluation/benchmark.py
------------------------
Benchmark runner: runs evaluation and prints a formatted report.
Usage:
    python evaluation/benchmark.py
    python evaluation/benchmark.py --queries evaluation/test_queries.json
"""

import sys
import json
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

from evaluation.evaluator import run_evaluation


def print_report(results: list):
    ok = [r for r in results if r.get("status") == "ok"]
    errors = [r for r in results if r.get("status") == "error"]

    if not ok:
        print("No successful evaluations.")
        return

    avg_faith    = sum(r.get("faithfulness",     0) for r in ok) / len(ok)
    avg_relevancy = sum(r.get("answer_relevancy", 0) for r in ok) / len(ok)
    avg_latency  = sum(r.get("latency_s",         0) for r in ok) / len(ok)
    avg_conf     = sum(r.get("confidence",         0) for r in ok) / len(ok)

    sims = [r["answer_similarity"] for r in ok if r.get("answer_similarity") is not None]
    avg_sim = sum(sims) / len(sims) if sims else None

    hits = [r["context_hit"] for r in ok if r.get("context_hit") is not None]
    hit_rate = sum(1 for h in hits if h) / len(hits) if hits else None

    print(f"\n{'='*60}")
    print(f"  📊 RAG Benchmark Report")
    print(f"{'='*60}")
    print(f"  Total test cases : {len(results)}")
    print(f"  Successful       : {len(ok)}")
    print(f"  Errors           : {len(errors)}")
    print(f"{'='*60}")
    print(f"  Avg Faithfulness     : {avg_faith:.3f}  (higher = less hallucination)")
    print(f"  Avg Answer Relevancy : {avg_relevancy:.3f}  (higher = better on-topic)")
    if avg_sim is not None:
        print(f"  Avg Answer Similarity: {avg_sim:.3f}  (vs ground truth)")
    if hit_rate is not None:
        print(f"  Context Hit Rate     : {hit_rate:.1%}  (correct doc retrieved)")
    print(f"  Avg Confidence       : {avg_conf:.3f}")
    print(f"  Avg Latency          : {avg_latency:.2f}s")
    print(f"{'='*60}\n")

    print("  Per-query breakdown:")
    for i, r in enumerate(ok, 1):
        print(
            f"  [{i:02d}] F={r.get('faithfulness',0):.2f} "
            f"R={r.get('answer_relevancy',0):.2f} "
            f"C={r.get('confidence',0):.2f} "
            f"Lat={r.get('latency_s',0):.1f}s | "
            f"{r['query'][:55]}"
        )

    if errors:
        print(f"\n  ❌ Errors ({len(errors)}):")
        for e in errors:
            print(f"    - {e['query'][:50]}: {e.get('error','')}")


def main():
    parser = argparse.ArgumentParser(description="Run RAG benchmark evaluation.")
    parser.add_argument(
        "--queries", type=str,
        default=str(Path(__file__).parent / "test_queries.json"),
        help="Path to golden Q&A JSON file"
    )
    parser.add_argument("--out", type=str, default=None, help="Save results to JSON")
    args = parser.parse_args()

    queries_path = Path(args.queries)
    if not queries_path.exists():
        print(f"❌ Test queries file not found: {queries_path}")
        sys.exit(1)

    print(f"\nRunning benchmark on: {queries_path}")
    results = run_evaluation(queries_path)
    print_report(results)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
