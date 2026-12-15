PY ?= python

test:
	$(PY) -m unittest

data:
	$(PY) benchmark/get_data.py

db:
	docker compose up -d

graph: data db
	$(PY) -m quarterline.build --split new

verify:
	$(PY) -m benchmark.verify

eval: graph
	$(PY) -m benchmark.evaluate --split new

eval-10k: db
	$(PY) -m benchmark.multihop_data
	$(PY) -m benchmark.multihop extract
	$(PY) -m benchmark.multihop build
	$(PY) -m benchmark.multihop eval --split test

app:
	$(PY) run.py
