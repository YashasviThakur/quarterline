"""LLM extraction: figure sentences in, (metric, value, sentence) out.

A figure is kept only if the sentence it points at really contains it.
"""
import re

from . import llm
from .data import figure_sentences

BATCH = 20
SYSTEM = """You list the figures in sentences from an earnings call.
Write one line per figure, nothing else:
sentence number | metric | value
metric: a short lower-case name of what is measured. Keep words like GAAP, non-GAAP, adjusted, guidance, growth
and the segment name. If the figure is for an earlier period (a comparison), end the name with "prior period".
value: exactly as written, with its unit."""


def parse_facts(reply, batch):
    facts = []
    for line in reply.splitlines():
        parts = [p.strip() for p in line.strip(" -*`").split("|")]
        if len(parts) != 3:
            continue
        number, metric, value = parts
        number, digits = number.rstrip("."), re.sub(r"[^\d.]", "", value).strip(".")
        if not (number.isdigit() and 1 <= int(number) <= len(batch) and digits and metric):
            continue
        sentence = batch[int(number) - 1]
        if not re.search(rf"(?<![\d.]){re.escape(digits)}(?![\d])", sentence.replace(",", "")):
            continue
        facts.append({"metric": metric.lower()[:80], "value": value[:60], "sentence": sentence})
    return facts


def of_text(text, label):
    """`label` names the company and quarter, so the model knows what "this quarter" means."""
    found, sentences = [], figure_sentences(text)
    for start in range(0, len(sentences), BATCH):
        batch = sentences[start:start + BATCH]
        numbered = f"Call: {label}\n" + "\n".join(f"{n}. {s}" for n, s in enumerate(batch, 1))
        reply = llm.chat(SYSTEM, numbered, max_tokens=1600, context=8192, model=llm.EXTRACT_MODEL)
        found += parse_facts(reply["text"], batch)
    return found
