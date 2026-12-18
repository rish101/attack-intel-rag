"""
Unit tests on a tiny hand-built ATT&CK bundle. No download and no model weights needed.

    python -m pytest tests/ -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attack_data import AttackData, clean_text, normalize_name  # noqa: E402
from ask import ThreatIntelAssistant  # noqa: E402
from evaluate import build_queries, exclusions, metrics  # noqa: E402
from retrievers import (  # noqa: E402
    BM25,
    DenseTechniques,
    ProcedureKNN,
    rank_matrix,
    rrf_fuse,
    tokenize,
    with_fallback,
)


def ext(attack_id: str, url: str = "https://attack.mitre.org/x") -> list[dict]:
    return [{"source_name": "mitre-attack", "external_id": attack_id, "url": url}]


def technique(stix: str, tid: str, name: str, desc: str, tactic: str) -> dict:
    return {
        "type": "attack-pattern",
        "id": stix,
        "name": name,
        "description": desc,
        "external_references": ext(tid),
        "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": tactic}],
        "x_mitre_platforms": ["Windows"],
    }


def uses(src: str, dst: str, desc: str, source: str, url: str) -> dict:
    return {
        "type": "relationship",
        "id": f"relationship--{src[-3:]}-{dst[-3:]}",
        "relationship_type": "uses",
        "source_ref": src,
        "target_ref": dst,
        "description": desc,
        "external_references": [{"source_name": source, "url": url}],
    }


@pytest.fixture(scope="module")
def bundle() -> dict:
    objs = [
        {"type": "x-mitre-collection", "id": "x-mitre-collection--1", "x_mitre_version": "test"},
        {"type": "x-mitre-tactic", "id": "x-mitre-tactic--ia", "x_mitre_shortname": "initial-access"},
        {"type": "x-mitre-tactic", "id": "x-mitre-tactic--ex", "x_mitre_shortname": "execution"},
        {"type": "x-mitre-tactic", "id": "x-mitre-tactic--ca", "x_mitre_shortname": "credential-access"},
        {
            "type": "x-mitre-matrix",
            "id": "x-mitre-matrix--1",
            "tactic_refs": ["x-mitre-tactic--ia", "x-mitre-tactic--ex", "x-mitre-tactic--ca"],
        },
        technique("attack-pattern--001", "T1566", "Phishing",
                  "Adversaries may send phishing emails to gain access.(Citation: X)", "initial-access"),
        technique("attack-pattern--002", "T1566.001", "Spearphishing Attachment",
                  "Adversaries may send spearphishing emails with a malicious attachment.", "initial-access"),
        technique("attack-pattern--003", "T1059.001", "PowerShell",
                  "Adversaries may abuse PowerShell commands and scripts for execution.", "execution"),
        technique("attack-pattern--004", "T1003.001", "LSASS Memory",
                  "Adversaries may access credential material stored in LSASS process memory.", "credential-access"),
        {**technique("attack-pattern--005", "T9999", "Old Thing", "Revoked.", "execution"), "revoked": True},
        {
            "type": "intrusion-set",
            "id": "intrusion-set--g01",
            "name": "APT29",
            "aliases": ["APT29", "Cozy Bear", "Midnight Blizzard"],
            "description": "A test group.",
            "external_references": ext("G0016"),
        },
        {
            "type": "intrusion-set",
            "id": "intrusion-set--g02",
            "name": "FIN7",
            "aliases": ["FIN7"],
            "description": "Another test group.",
            "external_references": ext("G0046"),
        },
        {
            "type": "tool",
            "id": "tool--s01",
            "name": "at",
            "x_mitre_aliases": ["at"],
            "description": "Scheduling tool.",
            "external_references": ext("S0110"),
        },
        uses("intrusion-set--g01", "attack-pattern--002",
             "[APT29](https://attack.mitre.org/groups/G0016) sent spearphishing emails with a malicious ISO attachment.(Citation: R1)",
             "R1", "https://example.com/r1"),
        uses("intrusion-set--g01", "attack-pattern--003",
             "Cozy Bear used PowerShell scripts to run commands (T1059.001).", "R1", "https://example.com/r1"),
        uses("intrusion-set--g02", "attack-pattern--002",
             "FIN7 sent spearphishing emails with malicious Word attachments.", "R2", "https://example.com/r2"),
        uses("intrusion-set--g02", "attack-pattern--004",
             "FIN7 dumped LSASS process memory to steal credentials.", "R3", "https://example.com/r3"),
        uses("tool--s01", "attack-pattern--003",
             "at can be used at startup to schedule PowerShell commands.", "R4", "https://example.com/r4"),
        {
            "type": "x-mitre-detection-strategy",
            "id": "x-mitre-detection-strategy--d1",
            "name": "Detect spearphishing attachments",
            "external_references": ext("DET0001"),
        },
        {
            "type": "relationship",
            "id": "relationship--det",
            "relationship_type": "detects",
            "source_ref": "x-mitre-detection-strategy--d1",
            "target_ref": "attack-pattern--002",
        },
    ]
    return {"type": "bundle", "objects": objs}


@pytest.fixture(scope="module")
def data(bundle) -> AttackData:
    return AttackData(bundle)


# ----- loading -----

def test_clean_text_strips_citations_and_links():
    raw = "[APT29](https://attack.mitre.org/groups/G0016) used <code>cmd.exe</code>.(Citation: Foo 2020)"
    assert clean_text(raw) == "APT29 used cmd.exe."


def test_revoked_techniques_are_skipped(data):
    assert "T9999" not in data.techniques
    assert len(data.techniques) == 4


def test_subtechnique_names_include_parent(data):
    assert data.techniques["T1566.001"].name == "Phishing: Spearphishing Attachment"
    assert data.techniques["T1566.001"].parent == "T1566"


def test_detections_attach_to_techniques(data):
    assert data.techniques["T1566.001"].detections == ["DET0001 Detect spearphishing attachments"]


@pytest.mark.parametrize("name", ["Midnight Blizzard", "cozy-bear", "COZY BEAR", "G0016", "apt29"])
def test_aliases_resolve_to_one_group(data, name):
    assert data.resolve_actor(name).attack_id == "G0016"


def test_unknown_actor_returns_none(data):
    assert data.resolve_actor("Not A Real Group") is None


def test_normalize_name():
    assert normalize_name("Cozy-Bear ") == normalize_name("cozybear")


def test_procedures_sorted_in_kill_chain_order(data):
    procs = data.procedures_for(data.resolve_actor("APT29"))
    assert [p.technique_id for p in procs] == ["T1566.001", "T1059.001"]


def test_masking_hides_every_alias_and_ids(data):
    masked = data.mask_actor("Cozy Bear used PowerShell scripts (T1059.001).", "G0016")
    assert "Cozy" not in masked and "T1059" not in masked
    assert masked.startswith("the actor")


def test_masking_respects_word_boundaries(data):
    masked = data.mask_actor("at can be used at startup", "S0110")
    assert masked == "the actor can be used the actor startup"
    assert "startup" in masked and "the actorstartup" not in masked


# ----- retrieval -----

def test_tokenize_keeps_dotted_names():
    assert "cmd.exe" in tokenize("Ran cmd.exe and rundll32.exe")
    assert "the" not in tokenize("the actor ran the command")


def test_bm25_ranks_matching_doc_first():
    bm = BM25().fit(["phishing email attachment", "lsass memory dump", "powershell script"])
    scores = bm.score_many(["dumped lsass memory"])[0]
    assert int(np.argmax(scores)) == 1


def test_bm25_unknown_terms_score_zero():
    bm = BM25().fit(["phishing email", "lsass memory"])
    assert bm.score_many(["zzz qqq"]).sum() == 0


def test_knn_takes_best_example_per_technique():
    ids = ["A", "B"]
    knn = ProcedureKNN(ids, ["lsass dump", "phishing email", "lsass memory dump"], ["A", "B", "A"])
    scores = knn.score_many(["lsass memory dump"])
    assert scores[0, 0] > scores[0, 1]


def test_knn_exclusion_removes_examples():
    ids = ["A", "B"]
    knn = ProcedureKNN(ids, ["lsass dump", "phishing email"], ["A", "B"])
    scores = knn.score_many(["lsass dump"], exclude=[[0]])
    assert scores[0, 0] == -np.inf


def test_rank_matrix_and_rrf():
    a = np.array([[3.0, 1.0, 2.0]])
    assert rank_matrix(a).tolist() == [[0, 2, 1]]
    fused = rrf_fuse([a, np.array([[-np.inf, 5.0, 1.0]])])
    # column 0 is unscored by the second method, so it gets only 1/61 from the first
    assert fused[0, 0] == pytest.approx(1 / 61)
    assert fused[0, 1] == pytest.approx(1 / 63 + 1 / 61)


def test_with_fallback_keeps_primary_ahead():
    primary = np.array([[-np.inf, 0.1, 5.0]])
    fallback = np.array([[100.0, 0.0, 0.0]])
    order = np.argsort(-with_fallback(primary, fallback)[0]).tolist()
    assert order == [2, 1, 0]


def test_dense_path_with_fake_embedder():
    class FakeEmbedder:
        def encode(self, texts):
            vocab = ["phishing", "lsass", "powershell"]
            v = np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype=np.float32)
            return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)

    dense = DenseTechniques(["P", "L"], ["phishing email", "lsass memory"], FakeEmbedder())
    assert int(np.argmax(dense.score_many(["dump lsass"])[0])) == 1


# ----- evaluation -----

def test_queries_are_masked_and_carry_sources(data):
    queries = build_queries(data)
    assert len(queries) == 5
    assert all("APT29" not in q["text"] and "Cozy" not in q["text"] for q in queries)
    assert all(q["sources"] for q in queries)


def test_exclusions_block_same_actor_and_same_report(data):
    queries = build_queries(data)
    banned = exclusions(queries, same_actor=True)
    apt29 = [i for i, q in enumerate(queries) if q["actor"] == "G0016"]
    for i in apt29:
        assert set(apt29) <= set(banned[i])
    # without the strict setting a query is only blocked from itself
    loose = exclusions(queries, same_actor=False)
    assert all(loose[i] == [i] for i in range(len(queries)))


def test_metrics_perfect_and_parent():
    ids = ["T1", "T1.001", "T2"]
    parents = {"T1": "T1", "T1.001": "T1", "T2": "T2"}
    scores = np.array([[0.0, 1.0, 0.0], [0.9, 0.0, 0.1]])
    m = metrics(scores, ["T1.001", "T1.001"], ids, parents)
    assert m["recall@1"] == 0.5
    assert m["parent@1"] == 1.0


# ----- assistant -----

def test_group_question_routing(data):
    bot = ThreatIntelAssistant(data)
    out = bot.answer("What techniques does Midnight Blizzard use?")
    assert out.startswith("APT29 (G0016")
    assert "https://example.com/r1" in out


def test_technique_lookup(data):
    out = ThreatIntelAssistant(data).answer("T1566.001")
    assert "Spearphishing Attachment" in out and "DET0001" in out and "APT29" in out


def test_mapping_returns_evidence(data):
    hits = ThreatIntelAssistant(data).map_text("the attacker dumped lsass process memory credentials")
    assert hits[0]["technique"].attack_id == "T1003.001"
    assert hits[0]["evidence"].references[0]["url"] == "https://example.com/r3"


def test_abstains_on_off_topic(data):
    out = ThreatIntelAssistant(data).answer("best pizza in chicago")
    assert out.startswith("Nothing in ATT&CK matches")
