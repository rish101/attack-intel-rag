"""
Measure how well threat report text maps to the right ATT&CK technique.

Every ATT&CK procedure example is a sentence or two summarizing a public threat
report ("used PowerShell to download a second stage ...") with a known technique
label. Each one becomes a test query:

  - the actor's names and any technique IDs are masked out of the query
  - exact-duplicate texts are dropped
  - for the kNN method, a query may not match any example from the same actor,
    any example citing one of the same threat reports, or any example with
    identical text. This is the "new report about an actor we have not seen" case

Reported per method:
  recall@1 / @5 / @10   correct technique is the top hit, or in the top 5 / 10
  MRR                   mean reciprocal rank of the correct technique
  parent@1              top hit has the right base technique (T1059 for T1059.001)

Usage:
    python evaluate.py                  # BM25, kNN and hybrid
    python evaluate.py --dense          # also MiniLM embeddings (needs torch)
    python evaluate.py --limit 2000     # quick run on a random sample

Requires:
    pip install numpy scipy             (plus torch transformers for --dense)
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict

import numpy as np

from ask import MIN_SCORE
from attack_data import DEFAULT_PATH, AttackData
from retrievers import (
    DenseTechniques,
    ProcedureKNN,
    TechniqueBM25,
    rank_matrix,
    rrf_fuse,
    with_fallback,
)


# Questions ATT&CK cannot answer. ask.py should abstain on these, not guess.
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "How do I reset my Netflix password?",
    "Write a Python function that reverses a string",
    "What is the weather tomorrow?",
    "Who won the World Cup in 2018?",
    "Best pizza places in Chicago",
    "How do I bake chocolate chip cookies",
    "Explain the theory of relativity",
    "What time does the store close",
    "Recommend a good movie for tonight",
    "How tall is Mount Everest",
    "Translate hello into Spanish",
    "What are the rules of tennis doubles",
    "When is the next solar eclipse",
    "How do I change a flat tire",
    "Summarize the plot of Hamlet",
    "What is the stock price of Apple",
    "How many calories are in an apple",
    "Tips for a job interview",
    "Which laptop should I buy for college",
]


def build_queries(data: AttackData) -> list[dict]:
    """One masked, de-duplicated query per procedure example."""
    seen = set()
    queries = []
    for p in data.procedures:
        masked = data.mask_actor(p.text, p.actor_id)
        key = (" ".join(masked.lower().split()), p.technique_id)
        if key in seen:
            continue
        seen.add(key)
        queries.append(
            {
                "text": masked,
                "label": p.technique_id,
                "actor": p.actor_id,
                "dedupe": key[0],
                "sources": {r["url"] for r in p.references},
            }
        )
    return queries


def exclusions(queries: list[dict], same_actor: bool) -> list[list[int]]:
    """Example indices each query is not allowed to match."""
    by_actor = defaultdict(list)
    by_text = defaultdict(list)
    by_source = defaultdict(list)
    for i, q in enumerate(queries):
        by_actor[q["actor"]].append(i)
        by_text[q["dedupe"]].append(i)
        for url in q["sources"]:
            by_source[url].append(i)
    out = []
    for i, q in enumerate(queries):
        banned = set(by_text[q["dedupe"]])
        banned.add(i)
        if same_actor:
            banned.update(by_actor[q["actor"]])
            # Examples written from the same threat report are near-copies even
            # when the actor differs (a group and the malware it ran), so they go too.
            for url in q["sources"]:
                banned.update(by_source[url])
        out.append(sorted(banned))
    return out


def metrics(scores: np.ndarray, labels: list[str], ids: list[str], parents: dict) -> dict:
    col = {t: i for i, t in enumerate(ids)}
    truth = np.asarray([col[l] for l in labels])
    ranks = rank_matrix(scores)[np.arange(len(labels)), truth]
    top1 = np.argmax(scores, axis=1)
    parent_hit = np.mean([parents[ids[j]] == parents[l] for j, l in zip(top1, labels)])
    return {
        "recall@1": float(np.mean(ranks < 1)),
        "recall@5": float(np.mean(ranks < 5)),
        "recall@10": float(np.mean(ranks < 10)),
        "mrr": float(np.mean(1.0 / (ranks + 1))),
        "parent@1": float(parent_hit),
    }


def run(path: str, limit: int | None, seed: int, dense: bool, same_actor: bool) -> dict:
    data = AttackData.from_file(path)
    ids = sorted(data.techniques)
    texts = [data.techniques[t].text() for t in ids]
    parents = {t: data.techniques[t].parent for t in ids}

    examples = build_queries(data)
    banned = exclusions(examples, same_actor)
    eval_idx = list(range(len(examples)))
    if limit and limit < len(eval_idx):
        eval_idx = sorted(random.Random(seed).sample(eval_idx, limit))

    q_texts = [examples[i]["text"] for i in eval_idx]
    q_labels = [examples[i]["label"] for i in eval_idx]
    q_banned = [banned[i] for i in eval_idx]

    print(
        f"ATT&CK v{data.version}: {len(ids)} techniques, "
        f"{len(examples)} unique procedure examples, evaluating {len(eval_idx)} queries"
    )

    bm25 = TechniqueBM25(ids, texts).score_many(q_texts)
    knn_model = ProcedureKNN(ids, [e["text"] for e in examples], [e["label"] for e in examples])
    knn = knn_model.score_many(q_texts, exclude=q_banned)
    # A query whose technique has no other usable example cannot be answered by
    # kNN at all. Count those so the numbers are read in context.
    col = {t: i for i, t in enumerate(ids)}
    true_cols = [col[label] for label in q_labels]
    unreachable = int(np.sum(~np.isfinite(knn[np.arange(len(q_labels)), true_cols])))

    results = {
        "BM25 (technique descriptions)": metrics(bm25, q_labels, ids, parents),
        "kNN (labeled procedures)": metrics(knn, q_labels, ids, parents),
    }

    if dense:
        from embeddings import Embedder

        dense_scores = DenseTechniques(ids, texts, Embedder()).score_many(q_texts)
        results["Dense (MiniLM, masked pooling)"] = metrics(dense_scores, q_labels, ids, parents)
        results["kNN + Dense fallback"] = metrics(
            with_fallback(knn, dense_scores), q_labels, ids, parents
        )
        results["BM25 + Dense (RRF)"] = metrics(
            rrf_fuse([bm25, dense_scores]), q_labels, ids, parents
        )

    in_top = knn.max(axis=1)
    oos_top = knn_model.score_many(OUT_OF_SCOPE).max(axis=1)
    abstain = {
        "threshold": MIN_SCORE,
        "kept": float(np.mean(in_top >= MIN_SCORE)),
        "oos_rejected": float(np.mean(oos_top < MIN_SCORE)),
        "oos_n": len(OUT_OF_SCOPE),
        "in_p5": float(np.percentile(in_top[np.isfinite(in_top)], 5)),
        "oos_max": float(oos_top.max()),
    }

    return {
        "results": results,
        "abstain": abstain,
        "n": len(eval_idx),
        "techniques": len(ids),
        "unreachable_knn": unreachable,
        "version": data.version,
    }


def report(r: dict) -> None:
    print(f"\n=== Technique mapping, {r['n']} queries over {r['techniques']} techniques ===")
    print(f"{'method':34} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'MRR':>7} {'parent@1':>9}")
    for name, m in r["results"].items():
        print(
            f"{name:34} {m['recall@1']:7.1%} {m['recall@5']:7.1%} "
            f"{m['recall@10']:7.1%} {m['mrr']:7.3f} {m['parent@1']:9.1%}"
        )
    print(
        f"\n{r['unreachable_knn']} queries have no allowed example of their own technique, "
        "so kNN cannot rank them first. They still count as misses above."
    )
    print(f"Random guessing would give recall@1 of about {1 / r['techniques']:.2%}.")

    a = r["abstain"]
    print(f"\n=== Abstention at MIN_SCORE {a['threshold']} (ask.py) ===")
    print(f"report-text queries kept:      {a['kept']:.1%}  (5th percentile top score {a['in_p5']:.1f})")
    print(f"off-topic questions rejected:  {a['oos_rejected']:.0%} of {a['oos_n']}  (max top score {a['oos_max']:.1f})\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate report-to-technique mapping.")
    parser.add_argument("--data", default=DEFAULT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="evaluate a random sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dense", action="store_true", help="add MiniLM embeddings")
    parser.add_argument(
        "--allow-same-actor",
        action="store_true",
        help="let kNN match examples from the same actor or report (looser setting)",
    )
    args = parser.parse_args()
    report(run(args.data, args.limit, args.seed, args.dense, not args.allow_same_actor))


if __name__ == "__main__":
    main()
