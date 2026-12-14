"""Checks that need the data but no model: run with `python -m unittest -v`."""
import asyncio
import socket
import unittest
import uuid
from unittest import mock

from benchmark import score
from quarterline import answer, data, facts, graph, parse


class Grader(unittest.TestCase):
    def test_gold_scores_itself(self):
        for q in data.questions("base"):  # the 2024 questions are left alone until the final run
            self.assertEqual(score.score(q["answer"], q["answer"])["correct"], 1.0, q["answer"])

    def test_shares(self):
        gold = "34% in Q1, 33.2% in Q2, and 34.1% in Q3."
        self.assertEqual(score.score(gold, "Q1: 34%, Q2: 33.2%, Q3: 34.1%")["correct"], 1.0)
        swapped = score.score(gold, "Q1: 33.2%, Q2: 34%, Q3: 34.1%")
        self.assertLess(swapped["correct"], 0.5)
        self.assertEqual(score.score(gold, "unanswerable"), {"correct": 0.0, "refusal": 1.0, "incorrect": 0.0})
        self.assertEqual(score.score("unanswerable", "unanswerable")["correct"], 1.0)
        self.assertEqual(score.score("unanswerable", "It was 12%.")["incorrect"], 1.0)
        self.assertEqual(score.score("$1.92 billion", "1,920 million dollars")["correct"], 1.0)
        self.assertEqual(score.score("Crocs, Inc.", "Crocs")["correct"], 1.0)
        self.assertEqual(score.score("2021-Q2", "Q2 2021")["correct"], 1.0)
        self.assertLess(score.score("$17 million", "$17 million, $52 million")["correct"], 1.0)


class Budget(unittest.TestCase):
    def test_digits_count_one_each(self):
        self.assertGreater(data.tokens("$331.5 million in 2020"), data.tokens("cash was up in the year"))


class Parser(unittest.TestCase):
    def test_periods(self):
        last = data.period(2023, 4)
        span = lambda text: parse.parse(text, last).periods
        self.assertEqual(span("gross margin from Q1 to Q3 of 2021"), tuple(range(data.period(2021, 1), data.period(2021, 4))))
        self.assertEqual(span("sales from 2021-Q4 to 2023-Q2")[0], data.period(2021, 4))
        self.assertEqual(len(span("sales from 2021-Q4 to 2023-Q2")), 7)
        self.assertEqual(span("each quarter after 2023 Q1"), tuple(range(data.period(2023, 2), last + 1)))
        self.assertEqual(len(span("EPS in 2022")), 4)

    def test_covers_base_evidence(self):
        """Tuned on base only; never on the new (test) questions."""
        last = max(c.period for c in data.calls("base"))
        covered = total = 0
        for q in data.questions("base"):
            need = {(e["stock_code"], data.period(e["year"], e["quarter"])) for e in q["evidence_list"]}
            if not need:
                continue
            got = parse.parse(q["question"], last)
            periods = got.periods + parse.nearby(got.periods, last)
            total += 1
            covered += need <= {(t, p) for t in got.tickers for p in periods}
        self.assertGreaterEqual(covered / total, 0.95, f"{covered}/{total}")


class Pipeline(unittest.TestCase):
    def test_only_figures_in_the_sentence_survive(self):
        batch = ["Gross margin was 55.6% in the quarter.", "Revenue rose to $1,046 million."]
        reply = "1 | Gross margin | 55.6%\n2 | revenue | $1,046 million\n1 | made up | 12%\n7 | off list | 55.6%\nnoise"
        got = facts.parse_facts(reply, batch)
        self.assertEqual([(f["metric"], f["value"]) for f in got], [("gross margin", "55.6%"), ("revenue", "$1,046 million")])

    def test_one_excerpt_per_sentence_in_any_order(self):
        base = {"ticker": "A", "period": 1, "label": "A, 2020 Q1", "sentence": "Up 4% to $2 billion.", "url": ""}
        figures = [{**base, "metric": "growth", "value": "4%"}, {**base, "metric": "revenue", "value": "$2 billion"}]
        got = answer.grouped(figures)
        self.assertEqual(got, answer.grouped(figures[::-1]))
        self.assertEqual(got[0]["text"], 'A, 2020 Q1 | growth = 4%; revenue = $2 billion | "Up 4% to $2 billion."')

    def test_quarters_take_turns(self):
        items = [{"ticker": "A", "period": p, "text": "word " * 10, "n": n}
                 for n, p in enumerate([1, 1, 1, 2, 9])]
        order = [x["n"] for x in answer.spread(items, {1, 2})]
        self.assertEqual(order, [0, 3, 1, 2, 4])
        self.assertEqual(len(answer.fill(items, 30)), 2)


class Graph(unittest.TestCase):
    def test_round_trip_through_hydradb(self):
        try:
            socket.create_connection(("127.0.0.1", 7687), timeout=1).close()
        except OSError:
            self.skipTest("HydraDB is not running")
        call = data.Call("TEST", "Test Co", "tech", 2023, 1, "http://example.test", "Gross margin was 40% this quarter.")

        async def run():
            async with graph.connect(namespace=f"test{uuid.uuid4().hex[:8]}") as store:
                await graph.add(store, call)
                return await graph.walk(store, "TEST", {call.period})

        fake = lambda text, label: [{"metric": "gross margin", "value": "40%", "sentence": text}]
        with mock.patch.object(facts, "of_text", fake):
            got = asyncio.run(run())
        self.assertEqual([(f["value"], f["label"]) for f in got], [("40%", "Test Co, 2023 Q1")])


if __name__ == "__main__":
    unittest.main()
