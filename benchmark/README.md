# Benchmark

Reproduces every number in the main README. Run from the project folder, after the setup steps there.

    python benchmark/get_data.py                       # ECT-QA: 480 transcripts and the question sets
    docker compose up -d
    python -m quarterline.build --split new            # transcripts -> graph (the slow step, model runs locally)
    python -m benchmark.evaluate --split new           # all arms, both budgets

`make eval` does the same. Results land in `results/`: one row per question, arm and budget (`.jsonl`) and
the summary table (`.md`).

| file | what it is |
| --- | --- |
| `get_data.py` | downloads the data from the authors' repository |
| `evaluate.py` | runs the arms and writes the rows and the table |
| `verify.py` | re-grades the saved answers and adds 95% ranges; needs no model |
| `score.py` | the grader: no LLM judge, so every mark can be checked by hand |

Saved runs:

| files | what was run |
| --- | --- |
| `new-349q-2000.*` | the first four arms on the 2024 questions, frozen code (commit 45f0008) |
| `new-349q-hybrid.*` | the `hybrid` arm on the 2024 questions, added afterwards, run once |
| `base-200q.*` | `filtered`, `graph`, `hybrid` on 200 tuning questions: the run that decided `hybrid` stays |
| `base-40q.*` | all first four arms, 2,000 and 8,000 tokens, the last check before the code was frozen |

| `multihop_data.py` | FinMultiHopQA: downloads the test file and writes the frozen slice (`multihop_ids.json`) |
| `multihop.py` | builds the 10-K graph and scores evidence retrieval (`results/multihop-{dev,test}.*`) |

## The data

[ECT-QA](https://github.com/hanjiale/Temporal-GraphRAG): earnings-call transcripts of 24 companies, 2020-2024,
with gold answers. It has no train/test split, so the two question sets play those roles:

- `base` (656 questions, calls of 2020-2023): used while building.
- `new` (349 questions, 2024 added): run once, at the end, with nothing changed afterwards.

While choosing the benchmark, a few questions from both sets were read and a retrieval-ceiling check was run on
both. No rule or prompt was tuned against the 2024 set.

## The grader

For each gold value (a figure with its quarter, a company, or a quarter): correct, refused or incorrect. Figures
the question did not ask for count as incorrect. For an unanswerable question only a refusal without figures
is correct. The paper used an LLM judge and did not release it, so these numbers cannot be compared with its table.

## Caches

Model replies are cached in `cache/` (or `QL_CACHE`), so a second run needs no model. Delete the cache to
generate everything again.
