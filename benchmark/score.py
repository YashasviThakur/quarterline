"""Grade an answer by code: each gold value is correct, refused or incorrect; extra values are incorrect.

The three shares add to 1 per question, as in the ECT-QA paper. The paper used an LLM judge and did not
release it, so these numbers are not comparable with its table.
"""
import re

from quarterline.parse import companies

REFUSAL = re.compile(
    r"unanswerable|not (?:in|available|mentioned|provided|found|stated|disclosed)|no (?:information|data|mention)|"
    r"cannot (?:be )?(?:determined?|answer)|(?:do|does) not (?:contain|include|mention|provide)|insufficient", re.I)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mm": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
          "trillion": 1e12}
_NUMBER = re.compile(
    r"(?<![\w.])(-|negative |minus )?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?"
    r"(thousand|million|billion|trillion|bn|mm|k|m|b)?(?![A-Za-z])", re.I)
_QUARTER = re.compile(r"\bQ([1-4])[ -]*(?:of )?(20\d\d)\b|\b(20\d\d)[ -]*Q([1-4])\b|\bQ([1-4])\b", re.I)


def quarters(text):
    """Quarter mentions as (start, year or None, quarter)."""
    out = []
    for m in _QUARTER.finditer(text):
        year, q = (m[2], m[1]) if m[1] else (m[3], m[4]) if m[3] else (None, m[5])
        out.append((m.start(), int(year) if year else None, int(q)))
    return out


def numbers(text):
    """(value, quarter label or None) for every figure that is not part of a date."""
    marks = [(m.start(), m.end()) for m in _QUARTER.finditer(text)]
    labels = quarters(text)
    clean = list(text)
    for a, b in marks:
        clean[a:b] = " " * (b - a)
    clean = "".join(clean)
    out = []
    for m in _NUMBER.finditer(clean):
        whole, decimals, unit = m[2].replace(",", ""), m[3] or "", (m[4] or "").lower()
        if not decimals and not unit and len(whole) == 4 and 2015 <= int(whole) <= 2030:
            continue  # a year
        value = float(whole + decimals) * _SCALE.get(unit, 1) * (-1 if m[1] else 1)
        # the quarter written next to it: "34% in Q1" (after) or "Q1: 34%" (before)
        after = re.match(r"[^,;\n\d]{0,20}?(?:in|for|\()\s*$", clean[m.end():_next(labels, m.end())] or "x")
        label = None
        if after and _next(labels, m.end()) < len(text):
            label = next((y, q) for at, y, q in labels if at >= m.end())
        else:
            earlier = [(at, y, q) for at, y, q in labels if at < m.start()]
            if earlier and not re.search(r"[\d;\n]", clean[earlier[-1][0]:m.start()]):
                label = (earlier[-1][1], earlier[-1][2])
        out.append((value, label))
    return out


def _next(labels, start):
    return next((at for at, _, _ in labels if at >= start), 10 ** 9)


def _same(gold, pred):
    (g, gl), (p, pl) = gold, pred
    if abs(g - p) > max(abs(g) * 0.005, 1e-9):
        return False
    if not gl or not pl:
        return True
    return gl[1] == pl[1] and (gl[0] is None or pl[0] is None or gl[0] == pl[0])


def elements(gold):
    """What an answer must state: figures if the gold has any, else companies, else quarters."""
    figures = numbers(gold)
    if figures:
        return "number", figures
    named = companies(gold)[0]
    if named:
        return "company", [(t, None) for t in named]
    return "quarter", [((y, q), None) for _, y, q in quarters(gold)]


def _found(kind, answer):
    if kind == "number":
        return numbers(answer)
    if kind == "company":
        return [(t, None) for t in companies(answer)[0]]
    return [((y, q), None) for _, y, q in quarters(answer)]


def _match(kind, gold, pred):
    if kind == "number":
        return _same(gold, pred)
    if kind == "company":
        return gold[0] == pred[0]
    (gy, gq), (py, pq) = gold[0], pred[0]
    return gq == pq and (gy is None or py is None or gy == py)


def score(gold, answer):
    """Return {"correct", "refusal", "incorrect"} shares."""
    answer = answer.strip()
    refused = bool(REFUSAL.search(answer)) or not answer
    if gold.strip().lower().startswith("unanswerable"):
        clean = refused and not numbers(answer)
        return {"correct": float(clean), "refusal": 0.0, "incorrect": float(not clean)}
    kind, want = elements(gold)
    if not want:  # no checkable value in the gold answer: compare the words
        same = answer.lower().strip(" .") == gold.lower().strip(" .")
        return {"correct": float(same), "refusal": float(not same and refused), "incorrect": float(not same and not refused)}
    left = list(_found(kind, answer))
    matched = 0
    for element in want:
        hit = next((i for i, p in enumerate(left) if _match(kind, element, p)), None)
        if hit is not None:
            matched += 1
            left.pop(hit)
    missed = len(want) - matched
    extra = len(left)
    total = len(want) + extra
    return {"correct": matched / total,
            "refusal": (missed if refused else 0) / total,
            "incorrect": ((0 if refused else missed) + extra) / total}
