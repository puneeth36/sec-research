import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import voyageai
import os
from dotenv import load_dotenv

from db import connect
from search import search


GOLDEN_SET_PATH = Path("golden_set.jsonl")
RESULTS_PER_QUESTION = 5
# Questions about how something changed between filings. Reported separately and
# not gated yet, so the gated baseline stays comparable with earlier runs.
CHANGE_GROUP = "change_over_time"


def evidence_key(item):
    filing_date = item["filing_date"]
    if hasattr(filing_date, "isoformat"):
        filing_date = filing_date.isoformat()
    return item["ticker"], str(filing_date), item["chunk_index"]


def matches_evidence(result, expected, tolerance=0):
    ticker, filing_date, chunk_index = evidence_key(result)
    return any(
        ticker == expected_ticker
        and filing_date == expected_date
        and abs(chunk_index - expected_index) <= tolerance
        for expected_ticker, expected_date, expected_index in expected
    )


def retrieval_metrics(results, expected, tolerance=0):
    relevant = [
        any(matches_evidence(result, {evidence}, tolerance) for evidence in expected)
        for result in results[:RESULTS_PER_QUESTION]
    ]
    expected_found = sum(
        any(matches_evidence(result, {evidence}, tolerance) for result in results)
        for evidence in expected
    )
    first_relevant_rank = next(
        (rank for rank, is_relevant in enumerate(relevant, start=1) if is_relevant),
        None,
    )
    return {
        "recall_at_5": expected_found / len(expected) if expected else 0.0,
        "precision_at_5": sum(relevant) / RESULTS_PER_QUESTION,
        "mrr": 1 / first_relevant_rank if first_relevant_rank else 0.0,
    }


def describe(values):
    return f"min={min(values):.4f} median={median(values):.4f} max={max(values):.4f}"


def write_step_summary(markdown):
    """Append to the GitHub Actions job summary when running in CI."""
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write(markdown + "\n")


def main():
    parser = argparse.ArgumentParser(description="Retrieval eval against the golden set")
    parser.add_argument("--min-hit-at-5", type=float, help="Fail if strict overall Hit@5 is below this")
    parser.add_argument("--min-mrr", type=float, help="Fail if strict overall MRR is below this")
    args = parser.parse_args()

    load_dotenv()
    with GOLDEN_SET_PATH.open("r", encoding="utf-8") as source:
        questions = [json.loads(line) for line in source if line.strip()]

    client = voyageai.Client()
    connection = connect()
    metrics = defaultdict(lambda: defaultdict(list))
    distributions = defaultdict(lambda: {"top_scores": [], "keyword_counts": []})

    try:
        for item in questions:
            expected = {
                evidence_key(evidence)
                for evidence in item["expected_evidence"]
            }
            results = search(
                item["question"],
                top_k=RESULTS_PER_QUESTION,
                client=client,
                connection=connection,
            )
            top_score = results[0]["relevance_score"] if results else 0.0
            keyword_count = results[0]["keyword_match_count"] if results else 0
            group = item["query_style"]
            distributions[group]["top_scores"].append(top_score)
            distributions[group]["keyword_counts"].append(keyword_count)

            print(f"\n[{item['id']} | {group} | {item['answerability']}] {item['question']}")
            if item["answerability"] == "answerable":
                strict = retrieval_metrics(results, expected)
                adjacent = retrieval_metrics(results, expected, tolerance=1)
                for metric, value in strict.items():
                    metrics[group][f"strict_{metric}"].append(value)
                for metric, value in adjacent.items():
                    metrics[group][f"adjacent_{metric}"].append(value)
                strict_hit_at_1 = bool(results and matches_evidence(results[0], expected))
                strict_hit_at_5 = strict["recall_at_5"] > 0
                metrics[group]["strict_hit_at_5"].append(float(strict_hit_at_5))
                adjacent_hit_at_1 = bool(
                    results and matches_evidence(results[0], expected, tolerance=1)
                )
                adjacent_hit_at_5 = adjacent["recall_at_5"] > 0
                if group == CHANGE_GROUP:
                    # Share of the expected filings (years) with any passage in the
                    # top results: a change claim needs evidence from each of them.
                    expected_filings = {(ticker, date) for ticker, date, _ in expected}
                    found_filings = {evidence_key(result)[:2] for result in results}
                    coverage = len(expected_filings & found_filings) / len(expected_filings)
                    metrics[group]["filing_coverage"].append(coverage)
                    print(f"  filings covered={coverage:.3f}")
                print(
                    f"  strict Hit@1/5={strict_hit_at_1}/{strict_hit_at_5}; "
                    f"adjacent Hit@1/5={adjacent_hit_at_1}/{adjacent_hit_at_5}"
                )
                print(
                    f"  strict Recall@5={strict['recall_at_5']:.3f} "
                    f"Precision@5={strict['precision_at_5']:.3f} MRR={strict['mrr']:.3f}; "
                    f"adjacent Recall@5={adjacent['recall_at_5']:.3f} "
                    f"Precision@5={adjacent['precision_at_5']:.3f} MRR={adjacent['mrr']:.3f}"
                )

            top_result = results[0] if results else None
            print(
                f"  top_score={top_score:.4f}; keyword_matches={keyword_count}; "
                f"top_chunk={evidence_key(top_result) if top_result else 'none'}"
            )
            for rank, result in enumerate(results, start=1):
                exact = item["answerability"] == "answerable" and matches_evidence(result, expected)
                adjacent = item["answerability"] == "answerable" and matches_evidence(
                    result, expected, tolerance=1
                )
                markers = "exact" if exact else "adjacent" if adjacent else "-"
                print(
                    f"  {rank}. {evidence_key(result)} score={result['relevance_score']:.4f} "
                    f"rrf_rank={result['rrf_rank']} evidence={markers}"
                )
    finally:
        connection.close()

    print("\nANSWERABLE RETRIEVAL METRICS (macro averages)")
    group_counts = {
        group: len(metrics[group]["strict_mrr"])
        for group in ("well_specified", "vague")
    }
    combined_count = sum(group_counts.values())
    metric_names = ("recall_at_5", "precision_at_5", "mrr")
    headers = "group n | strict R@5 P@5 MRR | adjacent R@5 P@5 MRR"
    print(headers)
    for group in ("well_specified", "vague", "overall"):
        if group == "overall":
            count = combined_count
            values = {
                metric: [
                    value
                    for style in ("well_specified", "vague")
                    for value in metrics[style][f"strict_{metric}"]
                ]
                for metric in metric_names
            }
            adjacent_values = {
                metric: [
                    value
                    for style in ("well_specified", "vague")
                    for value in metrics[style][f"adjacent_{metric}"]
                ]
                for metric in metric_names
            }
        else:
            count = group_counts[group]
            values = {
                metric: metrics[group][f"strict_{metric}"]
                for metric in metric_names
            }
            adjacent_values = {
                metric: metrics[group][f"adjacent_{metric}"]
                for metric in metric_names
            }
        strict_summary = " ".join(
            f"{sum(values[metric]) / count:.3f}" for metric in metric_names
        )
        adjacent_summary = " ".join(
            f"{sum(adjacent_values[metric]) / count:.3f}"
            for metric in metric_names
        )
        print(f"{group} {count} | {strict_summary} | {adjacent_summary}")

    change = metrics[CHANGE_GROUP]
    change_count = len(change["strict_mrr"])
    change_summary = ""
    if change_count:
        def mean(values):
            return sum(values) / len(values)

        print(f"\nCHANGE-OVER-TIME RETRIEVAL (not gated, n={change_count})")
        print(
            f"strict Hit@5={mean(change['strict_hit_at_5']):.3f} "
            f"Recall@5={mean(change['strict_recall_at_5']):.3f} "
            f"MRR={mean(change['strict_mrr']):.3f}; "
            f"adjacent Recall@5={mean(change['adjacent_recall_at_5']):.3f}; "
            f"filings covered={mean(change['filing_coverage']):.3f}"
        )
        change_summary = (
            f"\nChange-over-time questions (not gated, n={change_count}): "
            f"Hit@5 {mean(change['strict_hit_at_5']):.3f}, "
            f"Recall@5 {mean(change['strict_recall_at_5']):.3f}, "
            f"filings covered {mean(change['filing_coverage']):.3f}\n"
        )

    print("\nTOP SCORE AND KEYWORD-MATCH DISTRIBUTIONS")
    for group in ("well_specified", "vague", CHANGE_GROUP, "unanswerable_control"):
        values = distributions[group]
        if not values["top_scores"]:
            continue
        print(
            f"{group} n={len(values['top_scores'])}: top_score "
            f"{describe(values['top_scores'])}; keyword_matches "
            f"min={min(values['keyword_counts'])} "
            f"median={median(values['keyword_counts']):.1f} "
            f"max={max(values['keyword_counts'])}"
        )

    answerable_groups = ("well_specified", "vague")
    hits = [v for g in answerable_groups for v in metrics[g]["strict_hit_at_5"]]
    mrrs = [v for g in answerable_groups for v in metrics[g]["strict_mrr"]]
    hit_at_5 = sum(hits) / len(hits) if hits else 0.0
    mrr = sum(mrrs) / len(mrrs) if mrrs else 0.0

    gates = []
    if args.min_hit_at_5 is not None:
        gates.append(("Hit@5", hit_at_5, args.min_hit_at_5))
    if args.min_mrr is not None:
        gates.append(("MRR", mrr, args.min_mrr))

    print(f"\nRETRIEVAL GATE (strict, n={len(hits)}): Hit@5={hit_at_5:.3f} MRR={mrr:.3f}")
    rows = []
    failed = False
    for name, value, threshold in gates:
        passed = value >= threshold
        failed |= not passed
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {value:.3f} (threshold {threshold:.3f}) {status}")
        rows.append(f"| {name} | {value:.3f} | {threshold:.3f} | {'✅' if passed else '❌'} |")

    write_step_summary(
        f"### Retrieval eval (strict, {len(hits)} answerable questions)\n\n"
        "| Metric | Value | Threshold | Result |\n| --- | --- | --- | --- |\n"
        + ("\n".join(rows) if rows else f"| Hit@5 | {hit_at_5:.3f} | – | – |\n| MRR | {mrr:.3f} | – | – |")
        + "\n"
        + change_summary
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
