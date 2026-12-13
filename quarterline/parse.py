"""Read a question without a model: which companies, which quarters, which metric."""
import re
from dataclasses import dataclass

from .data import period

# ticker -> names a question may use
ALIASES = {
    "ADSK US": ["autodesk"], "AON": ["aon"], "BIDU US": ["baidu"],
    "CINF": ["cincinnati financial"], "CROX": ["crocs"], "DXC": ["dxc"],
    "EOG": ["eog"], "EPAM US": ["epam"], "EPD": ["enterprise products"],
    "HD US": ["home depot"], "IRM": ["iron mountain"], "JD US": ["jd.com", "jd"],
    "MAC": ["macerich"], "MKL": ["markel"], "MPC": ["marathon petroleum", "marathon"],
    "O": ["realty income"], "OKE": ["oneok"], "OXY US": ["occidental", "oxy"],
    "PRU": ["prudential"], "SKX": ["skechers"], "SPG": ["simon property", "simon"],
    "VICI": ["vici"], "WDC": ["western digital"], "YUMC US": ["yum china", "yumc"],
}
_SUFFIX = (r"(?:\s+(?:inc|incorporated|corporation|corp|plc|company|group|properties|financial|petroleum"
           r"|technology|systems|partners|resources|u\.s\.a|l\.p)\b\.?,?)*(?:['’]s)?")
FIRST = period(2020, 1)
_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}


@dataclass(frozen=True)
class Query:
    tickers: tuple
    periods: tuple
    metric: str


def companies(text):
    low, found, rest = text.lower(), [], text
    for ticker, names in ALIASES.items():
        for name in names:
            pattern = rf"(?<![\w.]){re.escape(name)}(?![\w]){_SUFFIX}"
            hit = re.search(pattern, low, re.I)
            if hit:
                found.append((hit.start(), ticker))
                rest = re.sub(pattern, " ", rest, flags=re.I)
                break
    return tuple(t for _, t in sorted(found)), rest


def _normalise(text):
    t = text
    t = re.sub(r"\b(first|second|third|fourth)[ -]quarter\b", lambda m: f"Q{_WORDS[m[1].lower()]}", t, flags=re.I)
    t = re.sub(r"\bQ([1-4])[ -]*(?:of |in )?(20\d\d)\b|\b(20\d\d)[ -]*Q([1-4])\b",
               lambda m: f"<{m[2] or m[3]}Q{m[1] or m[4]}>", t, flags=re.I)
    # "Q1 to <2021Q3>" and "<2023Q2> and Q4" borrow the year from their neighbour
    for _ in range(3):
        t = re.sub(r"\bQ([1-4])\b(?=\s*(?:,|to|and|through|-|–)\s*(?:and\s+)?<(20\d\d)Q\d>)", r"<\2Q\1>", t, flags=re.I)
        t = re.sub(r"<(20\d\d)Q(\d)>(\s*(?:,|to|and|through|-|–)\s*(?:and\s+)?)Q([1-4])\b", r"<\1Q\2>\3<\1Q\4>", t, flags=re.I)
    return t


def periods(text, last):
    """Return (periods, text without the time words). `last` is the newest quarter indexed."""
    t = _normalise(text)
    marks = [(m.start(), period(m[1], m[2])) for m in re.finditer(r"<(20\d\d)Q(\d)>", t)]
    wanted = []
    if marks:
        first_at, first = marks[0]
        lead = t[max(0, first_at - 40):first_at].lower()
        if len(marks) == 1 and re.search(r"\b(after|following)\s*$", lead):
            wanted = range(first + 1, last + 1)
        elif len(marks) == 1 and re.search(r"\b(since|starting(?: from| in)?|from)\s*$", lead):
            wanted = range(first, last + 1)
        elif len(marks) == 1 and re.search(r"\b(before|prior to)\s*$", lead):
            wanted = range(FIRST, first)
        elif len(marks) == 1 and re.search(r"\b(until|up to|through|by)\s*$", lead):
            wanted = range(FIRST, first + 1)
        else:
            joins = [t[a:b] for (a, _), (b, _) in zip(marks, marks[1:])]
            if any(re.search(r">\s*(to|through|-|–|until)\s*(the end of\s*)?$", j, re.I) for j in joins) or (
                    len(marks) == 2 and re.search(r"\bbetween\b", t, re.I)):
                wanted = range(min(p for _, p in marks), max(p for _, p in marks) + 1)
            else:
                wanted = [p for _, p in marks]
    else:
        years = [int(y) for y in re.findall(r"\b(20[12]\d)\b", t)]
        edge = re.search(r"\b(before|prior to|after|since|until|up to)\s+(?:fiscal |the year )?(20[12]\d)\b", t, re.I)
        if edge and len(years) == 1:
            word, year = edge[1].lower(), years[0]
            wanted = {"before": range(FIRST, period(year, 1)), "prior to": range(FIRST, period(year, 1)),
                      "after": range(period(year, 4) + 1, last + 1), "since": range(period(year, 1), last + 1)
                      }.get(word, range(FIRST, period(year, 4) + 1))
        elif years:
            if len(years) == 2 and re.search(r"\b(from|between)\b[^.?]*\b(to|and|through)\b", t, re.I):
                years = range(min(years), max(years) + 1)
            wanted = [period(y, q) for y in years for q in (1, 2, 3, 4)]
            # guidance for a year is first given on the previous year's fourth-quarter call
            if re.search(r"\b(guidance|outlook|forecast|expect)", t, re.I):
                wanted += [period(y - 1, 4) for y in years if y - 1 >= 2020]
    rest = re.sub(r"<20\d\dQ\d>|\b20[12]\d\b|\bQ[1-4]\b", " ", t, flags=re.I)
    return tuple(sorted(set(wanted))) if marks or wanted else tuple(range(FIRST, last + 1)), rest


_FILLER = re.compile(
    r"\b(what|which|was|were|is|are|did|does|do|the|a|an|of|for|in|on|at|to|and|or|from|between|each|every|quarter|"
    r"quarters|year|after|before|since|during|over|period|among|company|companies|had|has|have|highest|lowest|"
    r"largest|smallest|most|least|achieve|achieved|report|reported|experience|experienced|record|recorded|"
    r"its|their|s)\b", re.I)


def nearby(wanted, last):
    """Calls that often hold a quarter's figure too: the one before (guidance) and the one a year
    later (year-ago comparison). Retrieval reads them after the asked quarters."""
    extra = {p + step for p in wanted for step in (-1, 4)} - set(wanted)
    return tuple(sorted(p for p in extra if FIRST <= p <= last))


def parse(question, last):
    tickers, rest = companies(question)
    wanted, rest = periods(rest, last)
    metric = " ".join(_FILLER.sub(" ", re.sub(r"[?,:;’'()<>]", " ", rest)).split())
    return Query(tickers, wanted, metric or question)
