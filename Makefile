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

app:
	$(PY) run.py
