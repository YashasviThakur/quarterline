# Quarterline

Ask a question across earnings calls and get each figure with the sentence it was read from.
For analysts who compare quarters and companies and have to show where every number came from.

Built on [HydraDB](https://github.com/hydra-db/hydradb) and [SelfGraph](https://github.com/hydra-db/selfgraph).
The model runs on this machine (Ollama): no API bill, and the documents do not leave it.

## How it works

1. **Build.** SelfGraph takes each transcript; a custom extractor asks the model for the figures in it and
   keeps one only if its sentence really contains it. The graph is stored in HydraDB:

       Company -HELD-> Call -REPORTS {value, sentence}-> Metric

2. **Ask.** Plain rules read the companies and quarters from the question. A company that is not in the
   filings is refused without calling the model. Otherwise the graph is walked from the company to the calls
   of those quarters to their figures, and the model words the answer from them.
3. **Check.** A code grader marks every gold value correct, refused or incorrect; extra figures count as
   incorrect.

## Results

349 questions of the 2024 set, run once on frozen code (commit 45f0008). Same local model (`qwen3.5:4b`), same
prompt, same 2,000-token budget for every method.

| method | correct (95% range) | refused | wrong | seconds per question | tokens in |
| --- | --- | --- | --- | --- | --- |
| **graph (HydraDB)** | **61.0%** (56.7 to 65.3) | 14.4% | 24.6% | 1.73 | 1,504 |
| filtered text search | 60.8% (56.4 to 65.1) | 18.4% | 20.8% | 1.21 | 1,405 |
| flat list of figures | 55.0% (50.3 to 59.7) | 25.3% | 19.7% | 1.61 | 2,008 |
| plain vector RAG (baseline) | 36.4% (31.6 to 41.2) | 53.3% | 10.4% | 0.99 | 1,866 |

- **Against plain vector RAG: +24.6 points** (95% range +20.1 to +29.1). The graph does better on 173
  questions and worse on 18.
- **Against filtered search: a tie** (+0.1, -4.2 to +4.4). Knowing which company and quarter to read is what
  wins; walking the graph adds no accuracy over filtering text by them.
- **The cost of answering more:** the graph gives more wrong answers than plain RAG (24.6% against 10.4%),
  which mostly refuses.
<!--8000-->

No API cost: everything ran on one 6 GB laptop GPU. Building the graph from 480 transcripts took 1 h 46 min
(about 13 seconds each), once.

**Check every number in seconds, with no model or database:**

    pip install -r requirements.txt
    python -m benchmark.verify

It re-grades every saved answer in `benchmark/results/` and recomputes the ranges. `make eval` reruns
everything from the transcripts.

## Who it is for

Anyone who has to put a number from an earnings call into a document and defend it: equity research analysts,
investor relations teams tracking what peers said, credit and corporate strategy teams.

- **The job:** "what did each of these companies report for this metric over these quarters, and where did
  they say it?" Today that means opening transcripts one by one.
- **What they get:** each figure with its sentence and a link to the transcript, a CSV export, and "Not in the
  filings" for a company that is not indexed.
- **Why it could be bought:** it runs on the team's own machine, so internal notes and documents under licence
  never leave it, and there is no per-question API bill.
- **How it could be sold** (a hypothesis we have not tested with buyers): a per-seat subscription for a
  team, with their own document sources added to the same graph.
- **What it needs first:** better extraction (many wrong answers trace to figures the small model never
  picked up), filings and investor presentations besides calls, and interviews with analysts.
## Run it

Needs Docker, [Ollama](https://ollama.com) and Python 3.10 or newer. Commands are PowerShell.

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    ollama pull qwen3.5:4b
    ollama pull nomic-embed-text
    .venv\Scripts\python benchmark\get_data.py
    docker compose up -d
    .venv\Scripts\python -m quarterline.build --split new
    .venv\Scripts\python run.py          # http://127.0.0.1:8790

With `make`: `make verify` checks the saved results, `make eval` builds the graph and runs every arm, `make test` runs the checks.

To try a small slice first:

    .venv\Scripts\python -m quarterline.build --only CROX
    .venv\Scripts\python -m benchmark.evaluate --only CROX

## Evaluation

Data: [ECT-QA](https://github.com/hanjiale/Temporal-GraphRAG), 480 transcripts of 24 companies, 2020-2024.
It is downloaded by `benchmark/get_data.py`, not stored here; the transcripts belong to their publishers.
How to reproduce, the split and the grader: [benchmark/](benchmark/README.md).

Four arms, same model, same prompt, same token budget (2,000 and 8,000):

| arm | what goes into the context |
| --- | --- |
| `vector` | chunks found by embeddings (the baseline) |
| `filtered` | chunks of the asked companies and quarters only, embeddings and BM25 (strong baseline) |
| `facts` | the extracted figures as a flat list |
| `graph` | figures reached through HydraDB |

Protocol: everything is tuned on the 2020-2023 questions (`--split base`). The 2024 set (`--split new`, 349
questions) is run once, at the end, with nothing changed afterwards.

## Limits

- The grader is code, not the LLM judge of the ECT-QA paper, so these numbers cannot be compared with the
  paper's table.
- The rules that read a question were written against the 2020-2023 questions.
- A SQL table with the same company and quarter filters would reach the same figures as the graph walk.
  The arms show what extraction and filtering each add.
- HydraDB 0.5.0 with local-folder storage cannot write again if the node is killed (fixed upstream, not yet
  released). Stop it with `docker compose stop`. If writes fail anyway, delete `.hydradb/` and build again:
  extraction is cached, so only the database writes repeat (about 1 second per transcript).
- A figure the extraction missed is invisible to the graph. For example, "72 company-owned stores" is not
  picked up, because only sentences with money, percentages and a few units are read.
- The hosted demo words answers with a hosted model and ranks without embeddings, so it is not the setup that
  was measured.

## When it was written

The Prove It hackathon ran from 13 December 2026, 9 AM IST. A first version of this code was written the evening
before (12 December), before the start; the model runs, the results and everything after that were done inside
the window.

## Licence

MIT, see [LICENSE](LICENSE). The ECT-QA data and the transcripts are not part of this repository.
