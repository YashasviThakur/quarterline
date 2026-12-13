"""The graph, built by SelfGraph and stored in HydraDB:

    Company -HELD-> Call -REPORTS {value, sentence}-> Metric
"""
import asyncio
import os
import re

from selfgraph import HydraDBStore, SelfGraph
from selfgraph.models import Extraction

from . import facts

URI = os.getenv("HYDRADB_URI", "bolt://127.0.0.1:7687")
TOKEN = os.getenv("HYDRADB_TOKEN", "local-development-token-32-bytes")


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def company_id(ticker):
    return "company:" + _slug(ticker.split()[0])


class FigureExtractor:
    """SelfGraph's custom extractor: one transcript in, entities and relations out."""

    async def extract(self, document):
        m = document.metadata
        found = await asyncio.to_thread(facts.of_text, document.text, m["label"])
        company, call = company_id(m["ticker"]), "call:" + m["key"]
        entities = {
            company: {"id": company, "type": "Company", "name": m["company"]},
            call: {"id": call, "type": "Call", "name": m["label"],
                   "properties": {"period": m["period"], "url": m["url"]}},
        }
        relations = [{"id": f"relation:{m['key']}-held", "from_entity": company, "type": "HELD", "to_entity": call}]
        for i, fact in enumerate(found):
            metric = "metric:" + _slug(fact["metric"])
            entities.setdefault(metric, {"id": metric, "type": "Metric", "name": fact["metric"]})
            relations.append({"id": f"relation:{m['key']}-{i}", "from_entity": call, "type": "REPORTS", "to_entity": metric,
                              "properties": fact,
                              "evidence": [{"source_id": m["key"], "quote": fact["sentence"]}]})
        return Extraction.model_validate({"entities": list(entities.values()), "relations": relations})


def connect(namespace="default"):
    return SelfGraph(HydraDBStore(URI, auth=("neo4j", TOKEN)), extractor=FigureExtractor(), level="light",
                     namespace=namespace)


async def add(graph, call):
    await graph.insert.text(call.text, source_id=call.key, metadata={
        "key": call.key, "ticker": call.ticker, "company": call.company, "label": call.label,
        "period": call.period, "url": call.url})


async def walk(graph, ticker, periods):
    """Company -> its calls in the wanted quarters -> every figure each call reports."""
    held = await graph.neighbors(company_id(ticker), direction="out", types=["HELD"], limit=200)
    out = []
    for near in held.neighbors:
        period = near.entity.properties["period"]
        if period not in periods:
            continue
        reports = await graph.neighbors(near.entity.id, direction="out", types=["REPORTS"], limit=5000)
        out += [{**r.properties, "ticker": ticker, "period": period, "label": near.entity.name,
                 "url": near.entity.properties["url"]} for r in reports.relations]
    return out
