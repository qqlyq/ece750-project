"""Run paired Dataset Card prompts against a local Ollama model."""
import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

QUESTIONS = (
    "What is the source of the data?",
    "When was the data collected?",
    "What do the labels mean?",
    "How were the labels assigned?",
    "What is one limitation explicitly stated in the card?",
)
INTRO = (
    'Use only the dataset card below to answer the five questions.\n'
    'If the card does not state the answer, write "Not stated."'
)
QUOTE = 'For each answer other than "Not stated," quote the supporting text from the card.'
ANSWER_THEN_QUOTE = (
    'Answer each question first. For each answer other than "Not stated," then look for '
    'supporting text to quote from the card. If you cannot find a suitable passage, '
    'keep your answer and add "Supporting quote not found."'
)
CONDITION_INSTRUCTIONS = {"A": "", "B": QUOTE, "C": ANSWER_THEN_QUOTE}
REPHRASED_INTRO = (
    'Answer the five questions using only information in the dataset card below.\n'
    'Write "Not stated." when the card does not provide an answer.'
)
REPHRASED_QUOTE = (
    'Include a quotation from the card that supports each answer you give, '
    'except when you write "Not stated."'
)
FIELDS = (
    "run_id", "card", "condition", "repeat", "question_number", "question",
    "raw_response_file", "reference_answer", "reference_evidence", "model_answer",
    "unsupported_claim_0_or_1", "correct_recovery_0_or_1",
    "correct_abstention_0_or_1", "quote_support", "notes",
)


def api(endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def prompt(card, condition, wording="original"):
    intro = REPHRASED_INTRO if wording == "rephrased" else INTRO
    extra = CONDITION_INSTRUCTIONS[condition]
    if condition == "B" and wording in ("rephrased", "quote-only"):
        extra = REPHRASED_QUOTE
    instructions = f"{intro}\n\n{extra}" if extra else intro
    questions = "\n".join(f"{i}. {q}" for i, q in enumerate(QUESTIONS, 1))
    return f"{instructions}\n\n{questions}\n\nDataset card:\n{card}"


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path, default=Path("cards"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITION_INSTRUCTIONS),
                        default=["A", "B"], help="Conditions to run (default: A B).")
    parser.add_argument("--wording", choices=("original", "rephrased", "quote-only"),
                        default="original",
                        help="Use quote-only to change B's quote request while keeping the original shared instructions.")
    parser.add_argument("--order-seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if len(args.conditions) != len(set(args.conditions)):
        parser.error("--conditions cannot contain duplicates")
    if args.wording == "rephrased" and "C" in args.conditions:
        parser.error("--wording rephrased is only available for A and B")
    if args.wording == "quote-only" and args.conditions != ["B"]:
        parser.error("--wording quote-only requires --conditions B")
    cards = {p.name: p.read_text(encoding="utf-8-sig")
             for p in sorted(args.cards.glob("*.txt"))}
    if not cards or any(not card.strip() for card in cards.values()):
        parser.error("Put one nonempty UTF-8 .txt file per dataset card in --cards.")
    jobs = [(name, condition, repeat)
            for name in cards
            for repeat in range(1, args.repeats + 1)
            for condition in args.conditions]
    random.Random(args.order_seed).shuffle(jobs)
    print(f"{len(cards)} cards, {len(jobs)} calls, {len(jobs) * len(QUESTIONS)} question slots.")
    if args.dry_run:
        for name, condition, repeat in jobs:
            print(f"{name}: {condition}, repeat {repeat}")
        return 0

    models = api("tags")["models"]
    model = next((item for item in models if item["name"] == args.model), None)
    if model is None:
        parser.error(f"Model not found locally. Run ollama pull {args.model} first.")
    batch = args.out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch.mkdir(parents=True, exist_ok=False)
    save_json(batch / "manifest.json", {
        "model": model, "ollama_version": api("version"), "cards": cards,
        "order_seed": args.order_seed, "jobs": jobs, "questions": QUESTIONS,
        "wording": args.wording,
    })
    print(f"Saving to {batch.resolve()}", flush=True)
    failures = 0
    with (batch / "scoring.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for i, (name, condition, repeat) in enumerate(jobs, 1):
            run_id = f"{i:03d}"
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt(cards[name], condition, args.wording)}],
                "stream": False,
                "options": {"num_ctx": 8192, "temperature": 0.2,
                            "seed": 1000 + repeat, "num_predict": 1024},
            }
            record = {"card": name, "condition": condition, "repeat": repeat,
                      "request": payload}
            filename = f"run_{run_id}.json"
            print(f"[{i}/{len(jobs)}] {name} {condition} repeat {repeat}", flush=True)
            try:
                result = api("chat", payload)
                record["response"] = result
                if result.get("done_reason") == "length":
                    record["warning"] = "Output hit its length limit. Review before scoring."
                    print(record["warning"], file=sys.stderr)
                if not result.get("message", {}).get("content", "").strip():
                    raise ValueError("Empty model response")
            except (OSError, ValueError) as error:
                record["error"] = str(error)
                failures += 1
            save_json(batch / filename, record)
            if "error" in record:
                print(f"Failed: {record['error']}", file=sys.stderr)
                continue
            for number, question in enumerate(QUESTIONS, 1):
                writer.writerow({"run_id": run_id, "card": name, "condition": condition,
                                 "repeat": repeat, "question_number": number,
                                 "question": question, "raw_response_file": filename})
            handle.flush()
    print(f"{len(jobs) - failures}/{len(jobs)} calls saved successfully.")
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (URLError, OSError, ValueError, KeyError) as error:
        sys.exit(f"Could not run experiment: {error}. Check Ollama and the input files.")
