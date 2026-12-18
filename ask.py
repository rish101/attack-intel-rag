"""
Ask questions of MITRE ATT&CK and get answers grounded in cited threat reports.

Three kinds of question, routed automatically:

  "What techniques does Midnight Blizzard use?"
        resolves any vendor alias to the ATT&CK group, then lists its techniques
        in kill-chain order with the threat reports each one is cited from

  "Tell me about T1059.001"
        technique summary, detection strategies, mitigations, and which groups use it

  anything else, such as a paragraph pasted from a threat report
        maps the text to the most likely ATT&CK techniques and shows the most
        similar past procedure as evidence, with its source report

Every answer is built from retrieved ATT&CK records, so each claim points back to
a report URL. If nothing in the knowledge base matches, it says so instead of guessing.

Usage:
    python ask.py "What techniques does Cozy Bear use?"
    python ask.py "T1566.001"
    python ask.py "The attackers sent spearphishing emails with a malicious ISO attachment"
    python ask.py                      # interactive loop

Requires:
    pip install numpy scipy
"""

from __future__ import annotations

import argparse
import re
import textwrap

import numpy as np

from attack_data import DEFAULT_PATH, TECH_ID_RE, AttackData
from retrievers import ProcedureKNN, TechniqueBM25, tokenize, with_fallback

GROUP_QUESTION_RE = re.compile(
    r"(?:techniques?|ttps?|behaviou?rs?)\s+(?:does|do|did|has|have)\s+(.+?)\s+(?:use|used|employ)",
    re.IGNORECASE,
)
WRAP = 96
# Below this best-match score the text is treated as off-topic and the assistant
# abstains. Chosen from the score separation that evaluate.py prints.
MIN_SCORE = 12.0


def shorten(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rsplit(" ", 1)[0] + "..."


def first_sentences(text: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


class ThreatIntelAssistant:
    def __init__(self, data: AttackData):
        self.data = data
        self.ids = sorted(data.techniques)
        self.technique_bm25 = TechniqueBM25(
            self.ids, [data.techniques[t].text() for t in self.ids]
        )
        self.example_texts = [data.mask_actor(p.text, p.actor_id) for p in data.procedures]
        self.knn = ProcedureKNN(
            self.ids, self.example_texts, [p.technique_id for p in data.procedures]
        )

    # ----- routing -----

    def answer(self, question: str) -> str:
        question = question.strip()
        if not question:
            return "Ask about a threat group, an ATT&CK technique ID, or paste report text."

        match = GROUP_QUESTION_RE.search(question)
        if match:
            return self.answer_group(match.group(1).strip(" ?.\"'"))

        actor = self.data.resolve_actor(question.strip(" ?.\"'"))
        if actor:
            return self.answer_group(actor.name)

        ids = TECH_ID_RE.findall(question.upper())
        if ids and len(tokenize(TECH_ID_RE.sub("", question.upper()))) <= 4:
            return self.answer_technique(ids[0])

        return self.answer_mapping(question)

    # ----- answers -----

    def answer_group(self, name: str, per_tactic: int = 50) -> str:
        actor = self.data.resolve_actor(name)
        if actor is None:
            return (
                f"No ATT&CK group or software matches '{name}'. "
                "Try another alias or the ATT&CK ID (for example G0016)."
            )

        procs = self.data.procedures_for(actor)
        lines = [f"{actor.name} ({actor.attack_id}, {actor.kind})"]
        aliases = [a for a in actor.aliases if a != actor.name]
        if aliases:
            lines.append("Also tracked as: " + ", ".join(aliases))
        lines.append(textwrap.fill(first_sentences(actor.description), WRAP))
        lines.append(f"\n{len(procs)} documented techniques, in kill-chain order:\n")

        current = None
        shown = 0
        for p in procs:
            tech = self.data.techniques[p.technique_id]
            tactic = tech.tactics[0] if tech.tactics else "other"
            if tactic != current:
                current, shown = tactic, 0
                lines.append(f"[{tactic.replace('-', ' ').title()}]")
            if shown >= per_tactic:
                continue
            shown += 1
            lines.append(f"  {tech.attack_id} {tech.name}")
            lines.append(textwrap.indent(textwrap.fill(shorten(p.text), WRAP - 6), "      "))
            if p.references:
                ref = p.references[0]
                lines.append(f"      source: {ref['source']}  {ref['url']}")
        return "\n".join(lines)

    def answer_technique(self, tid: str) -> str:
        tech = self.data.techniques.get(tid)
        if tech is None:
            return f"{tid} is not an active technique in ATT&CK v{self.data.version}."

        users = sorted(
            {
                self.data.actors[p.actor_id].name
                for p in self.data.procedures
                if p.technique_id == tid and self.data.actors[p.actor_id].kind == "intrusion-set"
            }
        )
        lines = [
            f"{tech.attack_id} {tech.name}",
            f"Tactics: {', '.join(tech.tactics)}    Platforms: {', '.join(tech.platforms)}",
            textwrap.fill(first_sentences(tech.description, 3), WRAP),
            "",
            "Detection strategies:",
            *(f"  {d}" for d in tech.detections or ["(none listed)"]),
            "Mitigations:",
            *(f"  {m}" for m in tech.mitigations or ["(none listed)"]),
            f"\nUsed by {len(users)} tracked groups"
            + (": " + ", ".join(users[:25]) + (" ..." if len(users) > 25 else "") if users else ""),
        ]
        return "\n".join(lines)

    def map_text(self, text: str, k: int = 5) -> list[dict]:
        """Top k techniques for a piece of report text, with the evidence behind each."""
        if not tokenize(text) or self.knn.bm25.query_matrix([text]).nnz == 0:
            return []

        knn_scores = self.knn.score_many([text])
        bm25_scores = self.technique_bm25.score_many([text])
        ranked = with_fallback(knn_scores, bm25_scores)[0]
        order = np.argsort(-ranked)[:k]

        sims = self.knn.bm25.score_many([text])[0]  # over examples, in sorted order
        out = []
        for j in order:
            tid = self.ids[j]
            evidence = None
            if np.isfinite(knn_scores[0, j]):
                block = np.flatnonzero(self.knn.sorted_labels == j)
                best_sorted = block[np.argmax(sims[block])]
                proc = self.data.procedures[self.knn.order[best_sorted]]
                evidence = proc
            out.append(
                {
                    "technique": self.data.techniques[tid],
                    "score": float(knn_scores[0, j]) if np.isfinite(knn_scores[0, j]) else None,
                    "evidence": evidence,
                }
            )
        return out

    def answer_mapping(self, text: str) -> str:
        hits = self.map_text(text)
        if not hits or hits[0]["score"] is None or hits[0]["score"] < MIN_SCORE:
            return (
                "Nothing in ATT&CK matches that text closely enough to name a technique. "
                "Try pasting a longer passage that describes attacker behavior."
            )
        lines = ["Most likely ATT&CK techniques for this text:\n"]
        for rank, h in enumerate(hits, start=1):
            tech = h["technique"]
            score = f"{h['score']:.1f}" if h["score"] is not None else "n/a"
            lines.append(f"{rank}. {tech.attack_id} {tech.name}  (match score {score})")
            proc = h["evidence"]
            if proc is not None:
                actor = self.data.actors[proc.actor_id]
                lines.append(f"   closest past procedure ({actor.name}):")
                lines.append(textwrap.indent(textwrap.fill(shorten(proc.text, 200), WRAP - 6), "     "))
                if proc.references:
                    ref = proc.references[0]
                    lines.append(f"     source: {ref['source']}  {ref['url']}")
        return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions of MITRE ATT&CK.")
    parser.add_argument("question", nargs="?", help="question or report text")
    parser.add_argument("--data", default=DEFAULT_PATH)
    args = parser.parse_args()

    assistant = ThreatIntelAssistant(AttackData.from_file(args.data))
    if args.question:
        print(assistant.answer(args.question))
        return

    print("Ask about a group, a technique ID, or paste report text. Ctrl+C to quit.")
    while True:
        try:
            question = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        print(assistant.answer(question))


if __name__ == "__main__":
    main()
