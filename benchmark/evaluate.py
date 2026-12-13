"""Run the arms over the questions and print the table: python -m benchmark.evaluate --split new

--only CROX HD keeps questions that name only those companies (for a partly built graph; the facts and
vector arms then search only those companies too). --limit N takes a seeded sample.
"""
import argparse
import asyncio
import json
import random

from quarterline import answer, data, graph, llm, parse

from . import score


def pick(args):
    questions = data.questions(args.split)
    if args.only:
        keep = {t for t in parse.ALIASES if t.split()[0] in args.only}
        data.calls.cache_clear()
        everything = data.calls(args.split)
        subset = tuple(c for c in everything if c.ticker in keep and (not args.years or c.year in args.years))
        data.calls = answer.calls = lambda split="base": subset
        questions = [q for q in questions if q["evidence_list"] and all(
            e["stock_code"] in keep and (not args.years or int(e["year"]) in args.years) for e in q["evidence_list"])]
    if args.limit and args.limit < len(questions):
        questions = random.Random(args.seed).sample(questions, args.limit)
    return questions


async def main(args):
    questions = pick(args)
    if not questions:
        raise SystemExit("no questions match --only and --years; widen them")
    name = f"{args.split}-{len(questions)}q" + ("-subset" if args.only else "")
    out = data.ROOT / "benchmark" / "results" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    totals = {}
    async with graph.connect() as store:
        with out.open("w", encoding="utf-8") as f:
            for budget in args.budgets:
                for arm in args.arms:
                    for n, q in enumerate(questions, 1):
                        got = await answer.answer(arm, q["question"], args.split, budget, store)
                        marks = score.score(q["answer"], got["answer"])
                        row = {"n": n, "arm": arm, "budget": budget, "question": q["question"], "gold": q["answer"],
                               "answer": got["answer"], **marks, "seconds": got["seconds"],
                               "prompt_tokens": got["prompt_tokens"], "output_tokens": got["output_tokens"]}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        total = totals.setdefault((budget, arm), dict.fromkeys(
                            ["correct", "refusal", "incorrect", "seconds", "prompt_tokens", "output_tokens"], 0))
                        for key in total:
                            total[key] += row[key]
                    print(f"done {arm} at {budget}", flush=True)
    table = [f"{len(questions)} {args.split} questions, model {llm.MODEL}, extraction model {llm.EXTRACT_MODEL}", "",
             "| budget | arm | correct | refusal | incorrect | sec/q | tokens in | tokens out |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (budget, arm), t in totals.items():
        mean = {k: v / len(questions) for k, v in t.items()}
        table.append(f"| {budget} | {arm} | {mean['correct']:.3f} | {mean['refusal']:.3f} | {mean['incorrect']:.3f} | "
                     f"{mean['seconds']:.2f} | {mean['prompt_tokens']:.0f} | {mean['output_tokens']:.0f} |")
    out.with_suffix(".md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n" + "\n".join(table) + f"\n\nrows in {out}")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--split", default="base", choices=["base", "new"])
    args.add_argument("--arms", nargs="+", default=list(answer.ARMS), choices=answer.ARMS)
    args.add_argument("--budgets", nargs="+", type=int, default=[2000, 8000])
    args.add_argument("--only", nargs="*")
    args.add_argument("--years", nargs="*", type=int)
    args.add_argument("--limit", type=int)
    args.add_argument("--seed", type=int, default=0)
    asyncio.run(main(args.parse_args()))
