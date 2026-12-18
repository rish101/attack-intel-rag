"""
Load MITRE ATT&CK Enterprise data (STIX 2.1) into small Python objects.

ATT&CK is a public knowledge base of adversary behavior built from published
threat reports. Three parts of it are used here:

  techniques   what an attacker does (T1059.001 PowerShell, T1566 Phishing, ...)
  groups       tracked threat actors, with every vendor alias (APT29 is also
               Cozy Bear, NOBELIUM and Midnight Blizzard)
  procedures   "group X used technique Y" relationships. Each one is a short
               summary of a public threat report, with citations to the report URL.

Procedures double as labeled data: the text describes behavior, the relationship
says which technique it is. evaluate.py uses that to measure how well report text
can be mapped back to the right technique.

Usage:
    python attack_data.py --download     # fetch the latest Enterprise bundle

Requires: Python 3.10+ standard library only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
    "master/enterprise-attack/enterprise-attack.json"
)
DEFAULT_PATH = os.path.join("data", "enterprise-attack.json")

CITATION_RE = re.compile(r"\(Citation:[^)]*\)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://[^)]+)\)")
TECH_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
SPACE_RE = re.compile(r"\s+")

ACTOR_TYPES = ("intrusion-set", "campaign", "malware", "tool")


def clean_text(text: str) -> str:
    """Drop citation markers and markdown link targets, keep the readable words."""
    text = CITATION_RE.sub("", text or "")
    text = MD_LINK_RE.sub(r"\1", text)
    text = text.replace("<code>", "").replace("</code>", "")
    return SPACE_RE.sub(" ", text).strip()


def normalize_name(name: str) -> str:
    """Casefold and drop punctuation so 'Cozy-Bear' and 'cozy bear' match."""
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def is_active(obj: dict) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def attack_id(obj: dict) -> str | None:
    """The public ATT&CK ID (T1059.001, G0016, ...) of a STIX object."""
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


@dataclass
class Technique:
    attack_id: str
    name: str
    description: str
    tactics: list[str]
    platforms: list[str]
    parent_id: str | None = None
    detections: list[str] = field(default_factory=list)
    mitigations: list[str] = field(default_factory=list)

    @property
    def parent(self) -> str:
        """The base technique ID. T1059.001 -> T1059, T1566 -> T1566."""
        return self.attack_id.split(".")[0]

    def text(self) -> str:
        """The text that represents this technique for retrieval."""
        return f"{self.name}. {self.description}"


@dataclass
class Actor:
    attack_id: str
    name: str
    kind: str  # intrusion-set (group), campaign, malware, tool
    aliases: list[str]
    description: str

    def all_names(self) -> list[str]:
        names = [self.name] + [a for a in self.aliases if a != self.name]
        return names


@dataclass
class Procedure:
    actor_id: str
    technique_id: str
    text: str
    references: list[dict]


class AttackData:
    """An in-memory view of one ATT&CK Enterprise bundle."""

    def __init__(self, bundle: dict):
        objects = bundle["objects"]
        by_stix = {o["id"]: o for o in objects}
        self.version = next(
            (o.get("x_mitre_version") for o in objects if o["type"] == "x-mitre-collection"),
            "unknown",
        )

        self.tactic_order = self._tactic_order(objects, by_stix)
        self.techniques: dict[str, Technique] = {}
        stix_to_tech: dict[str, str] = {}
        for o in objects:
            if o["type"] != "attack-pattern" or not is_active(o):
                continue
            tid = attack_id(o)
            if not tid:
                continue
            tactics = [
                p["phase_name"]
                for p in o.get("kill_chain_phases", [])
                if p.get("kill_chain_name") == "mitre-attack"
            ]
            self.techniques[tid] = Technique(
                attack_id=tid,
                name=o["name"],
                description=clean_text(o.get("description", "")),
                tactics=tactics,
                platforms=o.get("x_mitre_platforms", []),
                parent_id=tid.split(".")[0] if "." in tid else None,
            )
            stix_to_tech[o["id"]] = tid

        # Sub-technique names are short ("PowerShell"), so prefix the parent name
        # for display: "Command and Scripting Interpreter: PowerShell".
        for tech in self.techniques.values():
            if tech.parent_id and tech.parent_id in self.techniques:
                tech.name = f"{self.techniques[tech.parent_id].name}: {tech.name}"

        self.actors: dict[str, Actor] = {}
        stix_to_actor: dict[str, str] = {}
        for o in objects:
            if o["type"] not in ACTOR_TYPES or not is_active(o):
                continue
            aid = attack_id(o)
            if not aid:
                continue
            aliases = o.get("aliases") or o.get("x_mitre_aliases") or []
            self.actors[aid] = Actor(
                attack_id=aid,
                name=o["name"],
                kind=o["type"],
                aliases=list(aliases),
                description=clean_text(o.get("description", "")),
            )
            stix_to_actor[o["id"]] = aid

        self.procedures: list[Procedure] = []
        for o in objects:
            if o["type"] != "relationship" or not is_active(o):
                continue
            src, dst, rel = o["source_ref"], o["target_ref"], o["relationship_type"]

            if rel == "uses" and src in stix_to_actor and dst in stix_to_tech:
                text = clean_text(o.get("description", ""))
                if not text:
                    continue
                refs = [
                    {"source": r.get("source_name", ""), "url": r.get("url", "")}
                    for r in o.get("external_references", [])
                    if r.get("url")
                ]
                self.procedures.append(
                    Procedure(stix_to_actor[src], stix_to_tech[dst], text, refs)
                )
            elif rel == "detects" and dst in stix_to_tech and src in by_stix:
                det = by_stix[src]
                if is_active(det):
                    label = f"{attack_id(det) or ''} {det.get('name', '')}".strip()
                    self.techniques[stix_to_tech[dst]].detections.append(label)
            elif rel == "mitigates" and dst in stix_to_tech and src in by_stix:
                mit = by_stix[src]
                if is_active(mit):
                    label = f"{attack_id(mit) or ''} {mit.get('name', '')}".strip()
                    self.techniques[stix_to_tech[dst]].mitigations.append(label)

        self._name_index: dict[str, str] = {}
        for actor in self.actors.values():
            for name in actor.all_names():
                # Group names win over software names if a string is shared.
                key = normalize_name(name)
                if key not in self._name_index or actor.kind == "intrusion-set":
                    self._name_index[key] = actor.attack_id
            self._name_index[normalize_name(actor.attack_id)] = actor.attack_id

    @staticmethod
    def _tactic_order(objects: list[dict], by_stix: dict) -> list[str]:
        """Tactic shortnames in kill-chain order, read from the matrix object."""
        for o in objects:
            if o["type"] == "x-mitre-matrix":
                return [
                    by_stix[ref]["x_mitre_shortname"]
                    for ref in o.get("tactic_refs", [])
                    if ref in by_stix
                ]
        return []

    @classmethod
    def from_file(cls, path: str = DEFAULT_PATH) -> "AttackData":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run: python attack_data.py --download"
            )
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def resolve_actor(self, name: str) -> Actor | None:
        """Find a group or software by name, alias or ID, ignoring case and punctuation."""
        aid = self._name_index.get(normalize_name(name))
        return self.actors.get(aid) if aid else None

    def procedures_for(self, actor: Actor) -> list[Procedure]:
        """Every technique an actor is documented using, in kill-chain order."""
        order = {t: i for i, t in enumerate(self.tactic_order)}

        def sort_key(p: Procedure):
            tech = self.techniques[p.technique_id]
            first = min((order.get(t, 99) for t in tech.tactics), default=99)
            return (first, p.technique_id)

        procs = [p for p in self.procedures if p.actor_id == actor.attack_id]
        return sorted(procs, key=sort_key)

    def mask_actor(self, text: str, actor_id: str) -> str:
        """Hide the actor's names and any ATT&CK IDs, so a query cannot cheat."""
        actor = self.actors[actor_id]
        for name in sorted(actor.all_names(), key=len, reverse=True):
            # Word boundaries matter: the "at" scheduling tool is an actor too.
            pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
            text = re.sub(pattern, "the actor", text, flags=re.IGNORECASE)
        return TECH_ID_RE.sub("", text)


def download(path: str = DEFAULT_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"Downloading ATT&CK Enterprise bundle to {path} ...")
    urllib.request.urlretrieve(ATTACK_URL, path)
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or summarize ATT&CK data.")
    parser.add_argument("--download", action="store_true", help="download the bundle")
    parser.add_argument("--path", default=DEFAULT_PATH)
    args = parser.parse_args()
    if args.download:
        download(args.path)
    data = AttackData.from_file(args.path)
    groups = sum(1 for a in data.actors.values() if a.kind == "intrusion-set")
    print(
        f"ATT&CK v{data.version}: {len(data.techniques)} techniques, "
        f"{groups} groups, {len(data.actors) - groups} software/campaigns, "
        f"{len(data.procedures)} procedure examples"
    )


if __name__ == "__main__":
    main()
