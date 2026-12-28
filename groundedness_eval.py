import argparse
import contextlib
import io
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import anthropic
from pydantic import BaseModel
from dotenv import load_dotenv

from agent import DEFAULT_MODEL, run_agent
from citations import CITATION_PATTERN, citation_keys
from db import connect


GOLDEN_SET_PATH = Path("golden_set.jsonl")
RESULTS_PATH = Path("groundedness_results.jsonl")
CHANGE_GROUP = "change_over_time"
LIST_MARKER = re.compile(r"^(\s*)(?:[-*+]\s+|\d+[.)]\s+)(.*)$")
# A line right after a table that says where its numbers come from.
TABLE_SOURCE_NOTE = re.compile(
    r"^\s*[*_]*(?:sources?|data|figures)\s*[*_]*:"
    r"|^\s*the\b.{0,60}\b(?:figures|numbers|values|data)\b.{0,30}\b(?:are|come|comes|is)\s+from\b",
    re.IGNORECASE,
)
JUDGE_SYSTEM = (
    "For every supplied claim_id, decide whether the text is a factual claim and, if "
    "so, whether all its material details are entailed by the cited chunk text supplied "
    "for that claim. Use no outside knowledge. A factual claim with no citation or a "
    "missing source is unsupported. Do not forgive plausible claims. Return one compact "
    "record for every claim_id, without restating the claim text."
)


class ClaimCheck(BaseModel):
    claim_id: int
    factual: bool
    supported: bool


class GroundednessReview(BaseModel):
    claims: list[ClaimCheck]


def citation_references(text):
    return [
        f"[{ticker} {filing_date} #{chunk_index}]"
        for ticker, filing_date, chunk_index in citation_keys(text)
    ]


def fetch_cited_sources(answer, connection):
    sources = {}
    for citation in citation_references(answer):
        match = re.fullmatch(r"\[(AAPL|MSFT|NVDA) (\d{4}-\d{2}-\d{2}) #(\d+)\]", citation)
        ticker, filing_date, chunk_index = match.groups()
        chunk_index = int(chunk_index)
        if citation in sources:
            continue
        rows = connection.run("""
            SELECT text
            FROM chunks
            WHERE ticker = :ticker AND filing_date = :filing_date AND chunk_index = :chunk_index
        """, ticker=ticker, filing_date=filing_date, chunk_index=chunk_index)
        sources[citation] = {
            "ticker": ticker,
            "filing_date": filing_date,
            "chunk_index": chunk_index,
            "found": bool(rows),
            "text": rows[0][0] if rows else "",
        }
    return sources


def extract_claim_units(answer):
    units = []
    paragraphs = []
    current_paragraph = []
    for line in answer.splitlines():
        if line.strip():
            current_paragraph.append(line)
        elif current_paragraph:
            paragraphs.append(current_paragraph)
            current_paragraph = []
    if current_paragraph:
        paragraphs.append(current_paragraph)

    def append_claims(text, inherited_citations=()):
        if re.fullmatch(r"\*{1,2}[^*]+\*{1,2}", CITATION_PATTERN.sub("", text).strip()):
            return
        line_citations = citation_references(text) or list(inherited_citations)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[*])", text):
            for piece in re.split(r";\s+(?=[A-Za-z0-9])", sentence):
                claim_text = CITATION_PATTERN.sub("", piece).strip(" \t-:;,.[]")
                if not claim_text:
                    continue
                citations = citation_references(piece) or line_citations
                units.append({
                    "claim_id": len(units) + 1,
                    "text": claim_text,
                    "citations": list(dict.fromkeys(citations)),
                })

    def build_list_tree(block):
        roots = []
        stack = []
        for raw in block:
            match = LIST_MARKER.match(raw)
            body = match.group(2)
            node = {
                "indent": len(match.group(1).expandtabs(4)),
                "text": CITATION_PATTERN.sub("", body).strip(),
                "citations": citation_references(body),
                "children": [],
            }
            while stack and stack[-1]["indent"] >= node["indent"]:
                stack.pop()
            (stack[-1]["children"] if stack else roots).append(node)
            stack.append(node)
        return roots

    def apply_list_citations(nodes, inherited=()):
        explicitly_cited = [node for node in nodes if node["citations"]]
        trailing = ()
        if len(explicitly_cited) == 1 and explicitly_cited[0] is nodes[-1]:
            trailing = tuple(nodes[-1]["citations"])
        for node in nodes:
            node["effective_citations"] = (
                tuple(node["citations"])
                or tuple(inherited)
                or trailing
            )
            child_inherited = ()
            if node["text"].rstrip().endswith(":"):
                child_inherited = node["effective_citations"]
            apply_list_citations(node["children"], child_inherited)

    def emit_list(nodes):
        for node in nodes:
            append_claims(node["text"], node["effective_citations"])
            emit_list(node["children"])

    # Table rows left with no citation wait for the next paragraph: a source note
    # right after a table ("Sources: [...]", "The 2024 figures are from [...]")
    # applies to its rows.
    uncited_table_rows = []
    for paragraph in paragraphs:
        if uncited_table_rows:
            first_line = paragraph[0]
            note_citations = citation_references(first_line)
            if note_citations and TABLE_SOURCE_NOTE.match(first_line):
                for unit in uncited_table_rows:
                    unit["citations"] = list(dict.fromkeys(note_citations))
            uncited_table_rows = []
        index = 0
        previous_text = ""
        previous_citations = []
        while index < len(paragraph):
            raw = paragraph[index]
            if LIST_MARKER.match(raw):
                block = []
                while index < len(paragraph) and LIST_MARKER.match(paragraph[index]):
                    block.append(paragraph[index])
                    index += 1
                roots = build_list_tree(block)
                inherited = (
                    previous_citations
                    if previous_citations and previous_text.rstrip().endswith(":")
                    else ()
                )
                apply_list_citations(roots, inherited)
                emit_list(roots)
                previous_text = block[-1]
                previous_citations = citation_references(previous_text)
                continue

            if raw.strip().startswith("|") and raw.strip().endswith("|"):
                table = []
                while (
                    index < len(paragraph)
                    and paragraph[index].strip().startswith("|")
                    and paragraph[index].strip().endswith("|")
                ):
                    table.append(paragraph[index])
                    index += 1
                row_references = [citation_references(row) for row in table]
                inherited = []
                if previous_citations and previous_text.rstrip().endswith(":"):
                    inherited = previous_citations
                elif (
                    row_references
                    and row_references[-1]
                    and sum(bool(references) for references in row_references) == 1
                ):
                    inherited = row_references[-1]
                first_row_unit = len(units)
                for row, references in zip(table, row_references):
                    clean_row = CITATION_PATTERN.sub("", row).strip().strip("|")
                    cells = [cell.strip() for cell in clean_row.split("|")]
                    if cells and all(
                        re.fullmatch(r":?-{3,}:?", cell)
                        for cell in cells
                        if cell
                    ):
                        continue
                    append_claims(
                        " | ".join(cell for cell in cells if cell),
                        references or inherited,
                    )
                table_units = units[first_row_unit:]
                if index == len(paragraph) and not any(unit["citations"] for unit in table_units):
                    uncited_table_rows = table_units
                previous_text = table[-1]
                previous_citations = citation_references(previous_text) or references
                continue

            citations = citation_references(raw)
            append_claims(raw, citations)
            previous_text = CITATION_PATTERN.sub("", raw).strip()
            previous_citations = citations
            index += 1
    return units


def judge_answer(question, answer, sources, judge_client, model):
    claim_units = extract_claim_units(answer)
    request = {
        "question": question,
        "claims": [
            {
                **claim,
                "cited_sources": [
                    {"citation": citation, **sources[citation]}
                    for citation in claim["citations"]
                    if citation in sources
                ],
            }
            for claim in claim_units
        ],
    }
    response = judge_client.messages.parse(
        model=model,
        max_tokens=4096,
        system=JUDGE_SYSTEM,
        output_format=GroundednessReview,
        messages=[{
            "role": "user",
            "content": json.dumps(request, ensure_ascii=False),
        }],
    )
    if response.parsed_output is None:
        raise ValueError("Groundedness judge returned no parsed claims")

    judge_results = {
        claim.claim_id: claim
        for claim in response.parsed_output.claims
    }
    checked_claims = []
    for claim in claim_units:
        judgment = judge_results.get(claim["claim_id"])
        if judgment is None:
            checked_claims.append({
                "claim_id": claim["claim_id"],
                "text": claim["text"],
                "citations": claim["citations"],
                "supported": False,
            })
            continue
        if not judgment.factual:
            continue
        citation_refs = claim["citations"]
        valid_refs = bool(citation_refs) and all(
            citation in sources and sources[citation]["found"]
            for citation in citation_refs
        )
        checked_claims.append({
            "claim_id": claim["claim_id"],
            "text": claim["text"],
            "citations": citation_refs,
            "supported": judgment.supported and valid_refs,
        })
    return checked_claims


def main():
    parser = argparse.ArgumentParser(description="Claim-level groundedness eval")
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="Results file. Existing records in it are reused (resume); use a new path for a fresh run.",
    )
    parser.add_argument(
        "--min-groundedness",
        type=float,
        help="Fail if overall claims-grounded fraction (e.g. 0.85) is below this",
    )
    args = parser.parse_args()
    results_path = args.output

    load_dotenv()
    questions = [
        json.loads(line)
        for line in GOLDEN_SET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [
        item for item in questions
        if item["answerability"] == "answerable"
    ]
    existing_records = []
    if results_path.exists():
        existing_records = [
            json.loads(line)
            for line in results_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    completed_ids = {record["id"] for record in existing_records}
    judge_client = anthropic.Anthropic()
    judge_model = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
    summaries = defaultdict(lambda: {
        "answers": 0,
        "answer_fractions": [],
        "passed_claims": 0,
        "total_claims": 0,
    })
    for record in existing_records:
        summary = summaries[record["query_style"]]
        summary["answers"] += 1
        summary["answer_fractions"].append(record["groundedness_fraction"])
        summary["passed_claims"] += record["grounded_claims"]
        summary["total_claims"] += record["total_claims"]

    with connect() as connection, results_path.open(
        "a" if existing_records else "w",
        encoding="utf-8",
    ) as results_file:
        for item in answerable:
            if item["id"] in completed_ids:
                print(f"{item['id']}: already saved; skipping")
                continue
            tool_log = io.StringIO()
            with contextlib.redirect_stdout(tool_log):
                answer = run_agent(item["question"])
            sources = fetch_cited_sources(answer, connection)
            claims = judge_answer(
                item["question"],
                answer,
                sources,
                judge_client,
                judge_model,
            )
            passed = sum(claim["supported"] for claim in claims)
            total = len(claims)
            answer_fraction = passed / total if total else 0.0
            group = item["query_style"]
            summary = summaries[group]
            summary["answers"] += 1
            summary["answer_fractions"].append(answer_fraction)
            summary["passed_claims"] += passed
            summary["total_claims"] += total

            record = {
                "audit_version": 2,
                "id": item["id"],
                "query_style": group,
                "question": item["question"],
                "answer": answer,
                "tool_calls": [
                    line.removeprefix("Tool call: ").strip()
                    for line in tool_log.getvalue().splitlines()
                    if line.startswith("Tool call: ")
                ],
                "sources": sources,
                "claims": claims,
                "grounded_claims": passed,
                "total_claims": total,
                "groundedness_fraction": answer_fraction,
            }
            results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            results_file.flush()
            completed_ids.add(item["id"])
            print(
                f"{item['id']} {group}: {passed}/{total} claims supported "
                f"({answer_fraction:.1%}); citations={len(sources)}",
                flush=True,
            )

    print("\nGROUNDEDNESS SUMMARY")
    all_fractions = []
    all_passed = 0
    all_claims = 0
    for group in ("well_specified", "vague"):
        summary = summaries[group]
        all_fractions.extend(summary["answer_fractions"])
        all_passed += summary["passed_claims"]
        all_claims += summary["total_claims"]
        mean_answer = (
            sum(summary["answer_fractions"]) / len(summary["answer_fractions"])
            if summary["answer_fractions"] else 0.0
        )
        claim_fraction = (
            summary["passed_claims"] / summary["total_claims"]
            if summary["total_claims"] else 0.0
        )
        print(
            f"{group} n={summary['answers']}: mean answer groundedness="
            f"{mean_answer:.1%}; claims grounded={summary['passed_claims']}/"
            f"{summary['total_claims']} ({claim_fraction:.1%})"
        )
    macro = sum(all_fractions) / len(all_fractions) if all_fractions else 0.0
    micro = all_passed / all_claims if all_claims else 0.0
    print(
        f"overall n={len(all_fractions)}: mean answer groundedness={macro:.1%}; "
        f"claims grounded={all_passed}/{all_claims} ({micro:.1%})"
    )
    # Change-over-time questions: reported on their own, not in the gate yet, so the
    # gated number stays comparable with earlier runs.
    change = summaries[CHANGE_GROUP]
    change_line = ""
    if change["answers"]:
        change_fraction = (
            change["passed_claims"] / change["total_claims"]
            if change["total_claims"] else 0.0
        )
        change_line = (
            f"{CHANGE_GROUP} n={change['answers']} (not gated): claims grounded="
            f"{change['passed_claims']}/{change['total_claims']} ({change_fraction:.1%})"
        )
        print(change_line)
    print(f"Per-claim audit saved to {results_path}")

    if args.min_groundedness is not None:
        passed_gate = micro >= args.min_groundedness
        status = "PASS" if passed_gate else "FAIL"
        print(
            f"\nGROUNDEDNESS GATE: {micro:.1%} claims grounded "
            f"(threshold {args.min_groundedness:.1%}) {status}"
        )
        summary_path = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as summary:
                summary.write(
                    f"### Groundedness eval ({len(all_fractions)} answers, {all_claims} claims)\n\n"
                    "| Metric | Value | Threshold | Result |\n| --- | --- | --- | --- |\n"
                    f"| Claims grounded | {all_passed}/{all_claims} ({micro:.1%}) | "
                    f"{args.min_groundedness:.1%} | {'✅' if passed_gate else '❌'} |\n"
                    + (f"\n{change_line}\n" if change_line else "")
                )
        if not passed_gate:
            sys.exit(1)


if __name__ == "__main__":
    main()
