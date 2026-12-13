"""Turn transcripts into the graph: python -m quarterline.build [--split new] [--only CROX HD] [--years 2023]"""
import argparse
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from selfgraph.errors import NotFoundError

from . import facts, graph
from .data import calls


async def built(store, call):
    try:
        got = await store.neighbors("call:" + call.key, direction="out", types=["REPORTS"], limit=1)
    except NotFoundError:
        return False
    return bool(got.relations)


async def main(args):
    todo = [c for c in calls(args.split)
            if (not args.only or c.ticker.split()[0] in args.only) and (not args.years or c.year in args.years)]

    def extract(call):  # fills the cache, several calls at a time; a failure must not end a long run
        try:
            return facts.of_text(call.text, call.label)
        except Exception as error:
            return error

    async with graph.connect() as store:
        todo = [c for c in todo if not await built(store, c)]
        print(f"{len(todo)} transcripts to build", flush=True)
        start, failed = time.perf_counter(), 0
        with ThreadPoolExecutor(args.workers) as pool:
            for n, (call, found) in enumerate(zip(todo, pool.map(extract, todo)), 1):
                try:
                    if isinstance(found, Exception):
                        raise found
                    await graph.add(store, call)  # its extraction is cached by now
                    note = f"{len(found)} figures"
                except Exception as error:
                    failed += 1
                    note = f"FAILED {type(error).__name__}: {error}"[:200]
                left = (time.perf_counter() - start) / n * (len(todo) - n) / 60
                print(f"{n}/{len(todo)} {call.key} {note}, about {left:.0f} min left", flush=True)
        if failed:
            raise SystemExit(f"{failed} transcripts failed; run the same command again to retry them")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--split", default="base", choices=["base", "new"])
    args.add_argument("--only", nargs="*", help="tickers, e.g. CROX HD")
    args.add_argument("--years", nargs="*", type=int)
    args.add_argument("--workers", type=int, default=1)
    asyncio.run(main(args.parse_args()))
