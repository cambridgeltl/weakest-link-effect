#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def read_jsonl_line(path: Path, line_num: int) -> dict:
    if line_num < 1:
        raise ValueError("line_num must be 1-based")
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if idx == line_num:
                return json.loads(line)
    raise ValueError(f"Line {line_num} not found in {path}")


def summarize_record(label: str, record: dict) -> str:
    lines = [f"== {label} =="]
    lines.append(f"question: {record.get('question')}")
    lines.append(f"answers: {record.get('answers')}")
    gold_docs = record.get("gold_docs", [])
    lines.append(f"gold_docs: {len(gold_docs)}")
    for i, doc in enumerate(gold_docs, start=1):
        meta = doc.get("doc_metadata", {})
        lines.append(f"  [gold {i}] id={doc.get('id')} title={doc.get('title')}")
        if "article_id" in meta:
            lines.append(f"           article_id={meta.get('article_id')} date={meta.get('date')}")
        if "paragraph_idx" in meta:
            lines.append(f"           paragraph_idx={meta.get('paragraph_idx')}")
        text = doc.get("text", "")
        lines.append(f"           text: {text}")
    distractors = record.get("distractor_docs", [])
    lines.append(f"distractor_docs: {len(distractors)}")
    if distractors:
        doc = distractors[0]
        meta = doc.get("doc_metadata", {})
        lines.append(f"  [distractor example] id={doc.get('id')} title={doc.get('title')}")
        if "article_id" in meta:
            lines.append(f"           article_id={meta.get('article_id')} date={meta.get('date')}")
        if "paragraph_idx" in meta:
            lines.append(f"           paragraph_idx={meta.get('paragraph_idx')}")
        lines.append(f"           text: {doc.get('text')}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check example records in MuSiQue/NeoQA JSONL files."
    )
    _project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--musique",
        default=str(_project_root / "dataset" / "processed_musique_bank" / "musique_bank_18docs.jsonl"),
        help="Path to MuSiQue JSONL",
    )
    parser.add_argument(
        "--neoqa",
        default=str(_project_root / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"),
        help="Path to NeoQA JSONL",
    )
    parser.add_argument(
        "--musique-lines",
        default="1,2",
        help="Comma-separated 1-based line numbers for MuSiQue examples",
    )
    parser.add_argument(
        "--neoqa-lines",
        default="1,194",
        help="Comma-separated 1-based line numbers for NeoQA examples",
    )
    args = parser.parse_args()

    musique_path = Path(args.musique)
    neoqa_path = Path(args.neoqa)

    musique_lines = [int(x.strip()) for x in args.musique_lines.split(",") if x.strip()]
    neoqa_lines = [int(x.strip()) for x in args.neoqa_lines.split(",") if x.strip()]

    for line_num in musique_lines:
        record = read_jsonl_line(musique_path, line_num)
        print(summarize_record(f"MuSiQue line {line_num}", record))
        print()

    for line_num in neoqa_lines:
        record = read_jsonl_line(neoqa_path, line_num)
        print(summarize_record(f"NeoQA line {line_num}", record))
        print()


if __name__ == "__main__":
    main()

