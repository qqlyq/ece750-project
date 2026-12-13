"""Score explicit incorrect abstentions using the pre-run answerability key."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_batch(directory, key):
    manifest = read_json(directory / "manifest.json")
    wording = manifest["wording"]
    if set(manifest["cards"]) != set(key):
        raise ValueError(f"{directory}: unexpected card set")
    expected = {tuple(job) for job in manifest["jobs"]}
    planned = {(card, arm, repeat) for card in key for arm in ("A", "B") for repeat in (1, 2)}
    if expected != planned or len(manifest["jobs"]) != len(planned):
        raise ValueError(f"{directory}: expected each of the {len(planned)} planned calls once")
    rows = []
    matched = {}
    question_pattern = re.compile(
        r"(?m)^\s*(?:\*\*)?(\d+)[.)]\s*(?:\*\*)?"
        r"(?:%s)\s*\**[ \t]*" % "|".join(map(re.escape, manifest["questions"])),
        re.IGNORECASE,
    )
    for path in sorted(directory.glob("run_*.json")):
        run = read_json(path)
        card, arm, repeat = (run[field] for field in ("card", "condition", "repeat"))
        job = (card, arm, repeat)
        if job not in expected or job in matched or "error" in run:
            raise ValueError(f"{path}: failed, duplicate, or unexpected call")
        matched[job] = run["request"]["options"]
        response = run["response"]["message"]["content"]
        positions = list(question_pattern.finditer(response))
        if [match.group(1) for match in positions] != list("12345"):
            positions = list(re.finditer(r"(?m)^[ \t]*(?:\*\*)?([1-5])[.)][ \t]+", response))
        if [match.group(1) for match in positions] != list("12345"):
            raise ValueError(f"{path}: review response layout manually")
        for index, position in enumerate(positions):
            end = positions[index + 1].start() if index < 4 else len(response)
            answer = response[position.end():end].strip(" \r\n")
            reference = key[card]["questions"][index]
            rows.append({
                "wording": wording, "card": card, "condition": arm, "repeat": repeat,
                "question": index + 1, "answerable": int(reference is not None),
                "reference": reference["answer"] if reference else "",
                "answer": answer,
                "starts_not_stated": int(bool(re.match(
                    r'^[\s:*\-"]*Not stated\b', answer, re.IGNORECASE
                ))),
                "file": str(path),
            })
    if set(matched) != expected:
        raise ValueError(f"{directory}: missing {len(expected - set(matched))} calls")
    return manifest, matched, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rephrased", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replacement", type=Path, nargs=2, metavar=("ORIGINAL", "REPHRASED"))
    args = parser.parse_args()
    key = read_json(Path(__file__).with_name("answerability.json"))["cards"]
    original, original_options, original_rows = score_batch(args.original, key)
    rephrased, rephrased_options, rephrased_rows = score_batch(args.rephrased, key)
    for field in ("cards", "model", "ollama_version", "jobs", "questions"):
        if original[field] != rephrased[field]:
            raise ValueError(f"Batches differ in {field}")
    if original_options != rephrased_options:
        raise ValueError("Batches differ in generation settings")
    rows = original_rows + rephrased_rows
    if args.replacement:
        replacement = read_json(Path(__file__).with_name("replacement") / "answerability.json")
        excluded = replacement["replaces"]
        rows = [row for row in rows if row["card"] != excluded]
        del key[excluded]
        key.update(replacement["cards"])
        for path, baseline, baseline_options in zip(
            args.replacement, (original, rephrased), (original_options, rephrased_options)
        ):
            manifest, options, scored = score_batch(path, replacement["cards"])
            for field in ("model", "ollama_version", "questions", "wording"):
                if manifest[field] != baseline[field]:
                    raise ValueError(f"Replacement differs in {field}")
            if any(value != baseline_options[excluded, arm, repeat]
                   for (_, arm, repeat), value in options.items()):
                raise ValueError("Replacement differs in generation settings")
            rows.extend(scored)
    counts = Counter()
    for row in rows:
        row["candidate_incorrect_abstention"] = row["answerable"] * row["starts_not_stated"]
        row["incorrect_abstention"] = row["candidate_incorrect_abstention"]
        paraphrase = row["answer"].strip() == "The source of the data is not stated."
        row["including_paraphrased_abstention"] = int(
            row["incorrect_abstention"] or (row["answerable"] and paraphrase)
        )
        counts[row["card"], row["wording"], row["condition"]] += row["incorrect_abstention"]
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("Explicit incorrect abstentions (Not stated):")
    print("Card | original A | original B | rephrased A | rephrased B")
    for card in sorted(key):
        print(card, *(counts[card, wording, arm] for wording in ("original", "rephrased") for arm in ("A", "B")))


if __name__ == "__main__":
    main()
