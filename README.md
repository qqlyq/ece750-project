# Does Asking for a Quote Help a Model Find Answers in Dataset Cards?

This ECE750T project tests whether asking for a quote changes how often a
language model misses information in a dataset card. We tested Qwen2.5 7B
on 15 English sentiment dataset cards.

**[Answer key for all 15 cards](answers/answer_key.csv)** ·
**[Model answers and scores](answers/model_answers.csv)**

## Verify the report tables

Open a terminal in the repository root and use Python 3.9 or later.
This check runs offline with the Python standard library.

```sh
python check_counts.py
```

The script checks the saved replies and scores, then prints Tables 1 and 2.
A successful run ends with the following line.

```text
Verified 600 rows from 120 calls on 15 cards.
```

## Files

| Path | Contents |
| --- | --- |
| [run_experiment.py](run_experiment.py) | Questions, exact prompts, and local Ollama runner |
| [check_counts.py](check_counts.py) | Offline check for both tables |
| [cards](cards/) and [cards_followup](cards_followup/) | First two groups of four cards |
| [answers](answers/) | One answer key and one file of model replies and scores for all 15 cards |
| [cards_expansion](cards_expansion/) | Last group, original evidence records, and scoring script |
| [results](results/) | Saved requests, responses, and batch settings |

The archive includes eight extra calls for XLM-T. The final analysis used
[BESSTIE](cards_expansion/replacement/) in its place because XLM-T and
TweetEval shared an English data source.

## Rerun the experiment (optional)

### Model and environment

- Python 3.9 or later
- Ollama 0.40.21 (version used in this study)
- Model: Qwen2.5-7B-Instruct (`qwen2.5:7b`)
- Temperature: 0.2
- Context window: 8,192 tokens
- Maximum output: 1,024 tokens per call

### Run the batches

Preview the first batch without installing Ollama.

```sh
python run_experiment.py --cards cards --dry-run
```

To generate new replies, install [Ollama](https://ollama.com/download),
start the application, and download the model.

```sh
ollama pull qwen2.5:7b
```

Run the following commands from the repository root. Each command runs
prompts A and B twice per card and saves a new batch in `reruns/`.

```sh
python run_experiment.py --cards cards --wording original --out reruns
python run_experiment.py --cards cards --wording rephrased --out reruns
python run_experiment.py --cards cards_followup --wording original --out reruns
python run_experiment.py --cards cards_followup --wording rephrased --out reruns
python run_experiment.py --cards cards_expansion --wording original --out reruns
python run_experiment.py --cards cards_expansion --wording rephrased --out reruns
python run_experiment.py --cards cards_expansion/replacement --wording original --out reruns
python run_experiment.py --cards cards_expansion/replacement --wording rephrased --out reruns
```

## Score new replies

For the first eight cards, fill in each batch’s scoring sheet using the
card text and [answer key](answers/answer_key.csv). Keep new scores separate
from the archived scores that `check_counts.py` reads.

For the final seven cards, replace the four `results/...` paths below with
the folders printed by the last four runs, in order. Leave the paths
unchanged to check the archived replies.

```sh
python cards_expansion/check_omissions.py results/03_expansion_original results/03_expansion_rephrased --replacement results/04_besstie_original results/04_besstie_rephrased --output expansion-check.csv
```

Review the new scores by hand if the model changes its output format or
gives an answer after writing `Not stated`.
