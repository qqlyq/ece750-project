# Does Asking for a Quote Help a Model Find Answers in Dataset Cards?

This ECE750T project tests whether asking for a quote changes how often a
language model misses information in a dataset card. We tested Qwen2.5 7B
on 15 English sentiment dataset cards.

**[Answer key for all 15 cards](answers/answer_key.csv)** ·
**[Model answers and scores](answers/model_answers.csv)**

The answer key has one row per card and one column per question.
`Not stated` means the card does not give the answer. The model answers
use the same card names and question numbers. For each question, the
eight rows cover two wordings, two prompts, and two runs.

Prompt A asks the model to use only the card and write `Not stated` if the
card has no answer. Prompt B adds a request for a quote. We tested two
versions of A and B. In the second version, we rewrote both the shared
instructions and the sentence asking for a quote.

## Results

| Prompt wording | A, no quote | B, quote requested | Difference (B minus A) |
| --- | ---: | ---: | ---: |
| Original | 24 / 96 | 44 / 96 | +20 |
| Rephrased | 21 / 96 | 13 / 96 | −8 |

Each number counts missed answers. Asking for quotes led to more misses
with the original prompts and fewer with the new prompts. These results
cover one model and 15 cards. They do not tell us whether the answers
the model gave were correct or which change in wording mattered.

## Check the results

Download the repository, extract it if needed, and open a terminal in the
folder containing this README. Use Python 3.9 or later. The check uses only
the Python standard library and works offline without Ollama.

```sh
python check_counts.py
```

The script prints the group counts for Table 1 and the card counts for
Table 2. It checks the prompts and answer excerpts against the saved
replies, applies the scoring rules below, and compares the totals with
the report. The last line should read:

```text
Verified 600 rows from 120 calls on 15 cards.
```

### How we counted misses

Each call included one card and five questions about the source, collection
period, label meanings, labeling method, and a limitation. The cards answered
48 of the 75 questions. We ran each prompt twice, giving 96 replies to check
for each combination of prompt and wording. Repeated replies on the same
card are related.

We counted a miss when the card gave an answer but the model started with
`Not stated` and gave no answer to that question. We checked each question
separately. One Yelp reply started with “Not stated directly” but went on to
give the labeling rule, so we counted it as answered.

We also tried a broader rule. It includes replies that copied a request for
more information on SST-2 or said the source was missing on Canadian news.
This gives 25 misses for the new A and 15 for the new B. The original counts
stay at 24 and 44. The script uses the saved answer key. You can check the
judgments by comparing the answer key with the card text.

## Files

| Path | Contents |
| --- | --- |
| [run_experiment.py](run_experiment.py) | Questions, exact prompts, and local Ollama runner |
| [check_counts.py](check_counts.py) | Offline check for both tables |
| [cards](cards/) and [cards_followup](cards_followup/) | First two groups of four cards |
| [answers](answers/) | One answer key and one file of model replies and scores for all 15 cards |
| [cards_expansion](cards_expansion/) | Last group, original evidence records, and scoring script |
| [results](results/) | Saved requests, responses, and batch settings |

Folder names identify the batch and prompt wording. For example,
`01_initial_original` and `01_initial_rephrased` cover the same four cards.
Each folder contains a `manifest.json` with the card text and
job order. The `run_*.json` files contain the prompts and model replies.
In `model_answers.csv`, `raw_file` points to the full reply.
`incorrect_abstention` marks a miss under the main rule and `omission`
uses the broader rule. A 1 means a miss. A 0 does not guarantee accuracy.

The last group originally included XLM-T. Its English data shared a source
with TweetEval sentiment. We kept those raw runs for review and used
BESSTIE from [replacement](cards_expansion/replacement/) in the final counts.
This explains the eight extra calls in the raw files.

## Run the model again (optional)

The saved runs used Ollama 0.40.21, `qwen2.5:7b`, temperature 0.2, an
8,192-token context, and up to 1,024 output tokens. We used seeds 1001 and
1002 for the two runs and seed 42 to shuffle the calls within each batch.
Different model files or software versions can change the replies.

Preview the first batch without a model:

```sh
python run_experiment.py --cards cards --dry-run
```

To generate new replies, install Ollama, start its local service, and run
the following commands from the project folder. The runner defaults to A
and B and two runs per card. New files go in `reruns/`.

```sh
ollama pull qwen2.5:7b
python run_experiment.py --cards cards --wording original --out reruns
python run_experiment.py --cards cards --wording rephrased --out reruns
python run_experiment.py --cards cards_followup --wording original --out reruns
python run_experiment.py --cards cards_followup --wording rephrased --out reruns
python run_experiment.py --cards cards_expansion --wording original --out reruns
python run_experiment.py --cards cards_expansion --wording rephrased --out reruns
python run_experiment.py --cards cards_expansion/replacement --wording original --out reruns
python run_experiment.py --cards cards_expansion/replacement --wording rephrased --out reruns
```

The runner creates a blank scoring sheet for each batch. For the first
eight cards, review each new reply against the corresponding card and the
matching question in `answers/answer_key.csv`. Record the new scores separately.
`check_counts.py` always reads the saved study scores.

For the last seven cards, this command checks the archived replies again.
To check a new run, replace the four paths with the last four folders
printed by the runner, in the same order.

```sh
python cards_expansion/check_omissions.py results/03_expansion_original results/03_expansion_rephrased --replacement results/04_besstie_original results/04_besstie_rephrased --output expansion-check.csv
```

Review the new scores by hand if the model changes its output format or
gives an answer after writing `Not stated`.
