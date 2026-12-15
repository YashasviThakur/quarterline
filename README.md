# Quarterline

Ask a question across earnings calls and get each figure with the sentence it was read from.
For analysts who compare quarters and companies and have to show where every number came from.

Built on [HydraDB](https://github.com/hydra-db/hydradb) and [SelfGraph](https://github.com/hydra-db/selfgraph).
The model runs on this machine (Ollama): no API bill, and the documents do not leave it.

![The app answering a question: four quarters of Crocs' gross margin, each with its sentence and transcript](docs/app.png)

**Measured on two public benchmarks:** [earnings calls](#results): 65.4% of answers correct against 36.4% for plain
vector RAG. [10-K filings](#second-benchmark-finding-the-evidence-in-10-k-filings): 66.3% of the evidence found
against 50.3%.

## How it works

1. **Build.** SelfGraph takes each transcript; a custom extractor asks the model for the figures in it and
   keeps one only if its sentence really contains it. The graph is stored in HydraDB:

       Company -HELD-> Call -REPORTS {value, sentence}-> Metric

2. **Ask.** Plain rules read the companies and quarters from the question. A company that is not in the
   filings is refused without calling the model. Otherwise the graph is walked from the company to the calls
   of those quarters to their figures. Those figures and the best text of the same calls go to the model, which
   words the answer from them.
3. **Check.** A code grader marks every gold value correct, refused or incorrect; extra figures count as
   incorrect.

## Results

349 questions of the 2024 set. Same local model (`qwen3.5:4b`), same prompt, same 2,000-token budget for every
method.

| method | correct (95% range) | refused | wrong | seconds per question | tokens in |
| --- | --- | --- | --- | --- | --- |
| **graph + text (HydraDB)** | **65.4%** (61.2 to 69.6) | 10.9% | 23.7% | 1.40 | 1,418 |
| graph only (HydraDB) | 61.0% (56.7 to 65.3) | 14.4% | 24.6% | 1.73 | 1,504 |
| filtered text search | 60.8% (56.4 to 65.1) | 18.4% | 20.8% | 1.21 | 1,405 |
| flat list of figures | 55.0% (50.3 to 59.7) | 25.3% | 19.7% | 1.61 | 2,008 |
| plain vector RAG (baseline) | 36.4% (31.6 to 41.2) | 53.3% | 10.4% | 0.99 | 1,866 |

**graph + text** gives half the budget to figures walked out of the graph and the rest to the filtered text.

| graph + text against | difference in points (95% range) | questions better / worse |
| --- | --- | --- |
| plain vector RAG | **+29.0** (+24.7 to +33.5) | 175 / 13 |
| filtered text search | +4.5 (+0.9 to +8.2) | 77 / 62 |
| graph only | +4.4 (+1.5 to +7.5) | 65 / 39 |

- **The graph alone only ties filtered search** (+0.1, -4.2 to +4.4). Knowing which company and quarter to read
  is most of the win. The graph's figures and the text together do better than either.
- **The cost of answering more:** 23.7% of answers are wrong, against 10.4% for plain RAG, which mostly refuses.

**The order of work, so you can judge it.** The first four methods were run once on the 2024 questions on frozen
code (commit 45f0008). Graph + text was designed after that run. We wrote down the rule first (keep it only if it
beats both graph and filtered search on 200 of the 2020-2023 questions; it scored 66.1% against 58.6% and 57.2%)
and then ran it once on 2024. Its 2024 number is therefore from a method chosen after we had seen the other 2024
results, though nothing in it was tuned on them.
## Second benchmark: finding the evidence in 10-K filings

[FinMultiHopQA](https://huggingface.co/datasets/domyn/FinMultiHopQA) asks questions whose evidence sits in two or
three passages of companies' annual reports. **802 questions** of its test split, scored by code on whether the
evidence passages are retrieved. Same embeddings and passages for every method; no answering model and no judge.

| method | recall@5 | recall@10 (95% range) | recall@20 | all evidence in top 10 |
| --- | --- | --- | --- | --- |
| **graph (HydraDB)** | **54.4%** | **66.3%** (63.9 to 68.6) | **77.3%** | **41.9%** |
| embeddings + BM25 | 49.6% | 62.9% (60.5 to 65.4) | 75.5% | 38.5% |
| filtered by company and year | 49.7% | 62.0% (59.6 to 64.5) | 75.4% | 35.7% |
| plain vector RAG (baseline) | 40.1% | 50.3% (47.8 to 52.9) | 62.6% | 26.8% |

Recall@10, graph minus: plain vector **+16.0 points** (+13.5 to +18.4), filtered +4.3 (+2.8 to +5.8), embeddings +
BM25 +3.4 (+1.4 to +5.4).

The graph is `Company -FILED {year}-> Passage -MENTIONS-> Name`, extracted with SelfGraph (the local model lists
the names; one is kept only if the passage contains it) and stored in HydraDB. The `graph` method is filtered
search plus two walks: from names the question spells out to the passages that mention them, and from the best
passages through a shared name to others.

What to know before comparing:

- **It is a slice.** The dataset publishes only a test split (15,600 questions, 96 companies). We drew 8 companies
  with a fixed seed and kept every question whose evidence is in their filings: 952, of which 150 (seeded) were
  used for tuning and 802 scored once, on code frozen at commit a33c13e.
- **The passage pool is the evidence pool.** It holds the 1,738 passages those questions cite, not whole filings,
  which makes retrieval easier than on full 10-Ks, for every method alike.
- **It measures retrieval, not answers.** The gold answers are free text and would need a model as judge.
- The numbers cannot be compared with other published results, which use other company sets or metrics.

    pip install pyarrow
    python -m benchmark.multihop_data      # downloads the test file, rebuilds the frozen slice
    python -m benchmark.multihop extract
    docker compose up -d
    python -m benchmark.multihop build
    python -m benchmark.multihop eval --split test


No API cost: everything ran on one 6 GB laptop GPU. Building the graph from 480 transcripts took 1 h 46 min
(about 13 seconds each), once.

**Check every number in seconds, with no model or database:**

    pip install -r requirements.txt
    python -m benchmark.verify

It re-grades every saved answer in `benchmark/results/` and recomputes the ranges. `make eval` reruns
everything from the transcripts (`make eval-10k` the second benchmark).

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

Five arms, same model, same prompt, same token budget (2,000 by default, 8,000 on the tuning set):

| arm | what goes into the context |
| --- | --- |
| `vector` | chunks found by embeddings (the baseline) |
| `filtered` | chunks of the asked companies and quarters only, embeddings and BM25 (strong baseline) |
| `facts` | the extracted figures as a flat list |
| `graph` | figures reached through HydraDB |
| `hybrid` | half the budget to the graph's figures, the rest to the filtered text |

Protocol: everything is tuned on the 2020-2023 questions (`--split base`). The 2024 set (`--split new`, 349
questions) is run once per method (see the order of work above).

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
