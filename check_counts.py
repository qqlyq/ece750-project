"""Verify the saved A/B scores against the model replies and print both tables."""
import csv
import json
import re
from pathlib import Path

from run_experiment import prompt

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "Initial four": ("amazon", "financial", "sentiment140", "sst-2"),
    "Follow-up four": ("imdb", "yelp_polarity", "poem_sentiment", "tweet_eval"),
    "Final seven": ("airline", "besstie", "canadian_news", "climate",
                    "financial_tweets", "finbert_news", "sentivent"),
}
CONDITIONS = ("original A", "original B", "rephrased A", "rephrased B")


def read_key(cards):
    key = {}
    with (ROOT / "answers/answer_key.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if [h[:2] for h in header[1:]] != [f"{i}." for i in range(1, 6)]:
            raise ValueError("Expected question columns 1 to 5 in order")
        for card, *answers in reader:
            if card in key or len(answers) != 5 or not all(a.strip() for a in answers):
                raise ValueError(f"Duplicate or incomplete answer key: {card}")
            key[card] = answers
    if set(key) != set(cards):
        raise ValueError("Expected one answer key row for each of the 15 cards")
    return key


def read_scores():
    with (ROOT / "answers/model_answers.csv").open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def check():
    cards = [card for group in GROUPS.values() for card in group]
    results = {card: [[0, 0, 0] for _ in CONDITIONS] for card in cards}
    seen, key = set(), read_key(cards)
    for row in read_scores():
        card = row["card"]
        arm, repeat = row["condition"], int(row["repeat"])
        wording = row["wording"]
        column = CONDITIONS.index(f"{wording} {arm}")
        question = int(row["question"])
        slot = (card, column, repeat, question)
        if slot in seen or repeat not in (1, 2) or question not in range(1, 6):
            raise ValueError(f"Duplicate or invalid row: {slot}")
        seen.add(slot)
        path = ROOT / row["raw_file"]
        record = json.loads(path.read_text(encoding="utf-8"))
        folder = "cards" if card in GROUPS["Initial four"] else "cards_followup"
        if card in GROUPS["Final seven"]:
            folder = "cards_expansion/replacement" if card == "besstie" else "cards_expansion"
        text = (ROOT / folder / (card + ".txt")).read_text(encoding="utf-8-sig")
        answer = row["response"]
        if (record["card"] != card + ".txt" or record["condition"] != arm
                or record["repeat"] != repeat
                or record["request"]["messages"][0]["content"] != prompt(text, arm, wording)
                or not answer.strip() or answer not in record["response"]["message"]["content"]):
            raise ValueError(f"Prompt or answer mismatch: {slot} in {path}")
        available = int(key[card][question - 1] != "Not stated")
        # One Yelp reply starts with "Not stated directly" but gives the rule.
        starts = re.match(r'^[\s:*"-]*Not stated\b', answer, re.I)
        miss = int(available and bool(starts) and not answer.startswith("Not stated directly, but"))
        broad = int(miss or (available and answer.strip() in {
            "Annotation process [More Information Needed]",
            "The source of the data is not stated.",
        }))
        saved = row["omission"]
        if (miss, broad) != (int(row["incorrect_abstention"]), int(saved)):
            raise ValueError(f"Score mismatch: {slot}")
        for i, value in enumerate((available, miss, broad)):
            results[card][column][i] += value
    if len(seen) != 600:
        raise ValueError(f"Expected 600 rows, found {len(seen)}")

    def totals(group, metric):
        return [sum(results[c][i][metric] for c in group) for i in range(4)]

    print("Table 1 | Checked per prompt | " + " | ".join(CONDITIONS))
    for label, group in list(GROUPS.items()) + [("All 15", cards)]:
        print(label, totals(group, 0)[0], *totals(group, 1), sep=" | ")
    print("\nTable 2 | " + " | ".join(CONDITIONS))
    for card in cards:
        print(card, *totals([card], 1), sep=" | ")
    print("\nBroader count", *totals(cards, 2), sep=" | ")
    if [totals(cards, i) for i in range(3)] != [
            [96] * 4, [24, 44, 21, 13], [24, 44, 25, 15]]:
        raise ValueError("The totals differ from the report.")
    print("Verified 600 rows from 120 calls on 15 cards.")


if __name__ == "__main__":
    check()
