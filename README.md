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

With `make`: `make eval` builds the graph and runs every arm; `make test` runs the checks.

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
- No results yet.

## When it was written

The Prove It hackathon ran from 13 December 2026, 9 AM IST. A first version of this code was written the evening
before (12 December), before the start; the model runs, the results and everything after that were done inside
the window.

## Licence

MIT, see [LICENSE](LICENSE). The ECT-QA data and the transcripts are not part of this repository.
