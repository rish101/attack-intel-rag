# ATT&CK Threat Intel Retrieval

A retrieval tool for cyber threat intelligence built on
[MITRE ATT&CK](https://attack.mitre.org/), the public knowledge base of adversary
tactics, techniques, and procedures (TTPs) drawn from published threat reports.

It answers three kinds of questions, and every answer cites the threat report
behind it:

1. **"What techniques does Midnight Blizzard use?"** Resolves any vendor alias
   (Microsoft, Mandiant, CrowdStrike names) to the ATT&CK group and lists its
   techniques in kill-chain order, each with its source report.
2. **"T1566.001"** Technique summary, ATT&CK detection strategies, mitigations,
   and the threat groups known to use it.
3. **Pasted report text.** Maps a paragraph from a threat report to the most
   likely ATT&CK techniques and shows the closest past procedure as evidence.
   Abstains when the text matches nothing.

The embedding code (`embeddings.py`, attention-mask-weighted mean pooling over
all-MiniLM-L6-v2) comes from my earlier
[support ticket RAG project](https://github.com/rish101/MyWikis-Support-Tickets).

## Results

Every ATT&CK procedure example is a short summary of a public threat report with
a known technique label, so each one is a test case: hide the label, mask the
actor's names and any technique IDs, and see whether the text maps back to the
right technique.

Evaluated on ATT&CK v20.1: 17,116 unique procedure examples, 706 techniques.

| Method | Recall@1 | Recall@5 | Recall@10 | MRR | Parent@1 |
|---|---|---|---|---|---|
| BM25 over technique descriptions (baseline) | 28.7% | 52.1% | 62.0% | 0.398 | 37.4% |
| kNN over labeled procedure examples | **56.7%** | **82.5%** | **88.4%** | **0.681** | **63.3%** |

Random guessing gives a recall@1 of 0.14%.

The kNN numbers use a strict split. A query may not match any example from the
same actor, any example citing the same threat report, or any example with
identical text. That simulates a new report about an actor the system has not
seen. Surprisingly, loosening the rule to allow same-actor matches *lowers*
recall@1 to 51.7%: an actor's other procedures share its malware and tool names,
so they pull in the wrong techniques.

**Abstention.** At `MIN_SCORE = 12.0`, 94.1% of real report-text queries are
answered and 18 of 20 off-topic questions ("best pizza in Chicago") are rejected.

Two things that did not work, kept here because they shaped the design:

* Equal-weight reciprocal rank fusion of BM25 and kNN *lowered* recall@1 from
  56.7% to 48.4%, because weak BM25 ranks dragged down good kNN ranks. A weight
  sweep on half the queries never improved recall@1 over kNN alone, so fusion was
  dropped for this task.
* Deduplicating on raw text left near-duplicates that differed only by actor
  name. Deduplicating on masked text, and blocking same-report examples, removed 520
  near-duplicate queries and dropped kNN recall@1 from 58.9% to the honest 56.7%.

## Running it

```bash
pip install -r requirements.txt
python attack_data.py --download        # fetch the latest ATT&CK Enterprise bundle (~55 MB)

python ask.py "What techniques does Cozy Bear use?"
python ask.py "T1003.001"
python ask.py "The attackers sent an ISO attachment that sideloaded a DLL, then dumped LSASS"
python ask.py                           # interactive

python evaluate.py                      # full evaluation, about 10 seconds
python evaluate.py --dense              # add MiniLM embeddings (needs torch, transformers)
python -m pytest tests/ -v              # 29 unit tests, no download or model needed
```

## Files

| File | Purpose |
|---|---|
| `attack_data.py` | Parses the ATT&CK STIX 2.1 bundle into techniques, actors, and procedures. Alias resolution, citation cleanup, actor masking. |
| `retrievers.py` | Sparse-matrix BM25, label-voting kNN, optional dense retrieval, rank fusion. |
| `ask.py` | Question routing and cited answers. |
| `evaluate.py` | Leakage-controlled evaluation and abstention analysis. |
| `embeddings.py` | MiniLM embedding wrapper with masked mean pooling. |
| `tests/test_pipeline.py` | Unit tests on a tiny hand-built ATT&CK bundle. |

## Design notes

**Why kNN beats matching technique descriptions.** Official descriptions are
written in general terms ("Adversaries may abuse PowerShell..."). Report text is
concrete ("ran a Base64-encoded script via powershell.exe -enc"). Past procedure
examples are written the same concrete way, so they are a much closer match than
the definitions.

**Masking.** Actor names are replaced with "the actor" using word-boundary matches.
That matters because one ATT&CK tool is literally named `at`, and a naive replace
mangles every word containing those letters.

**BM25 as one sparse matrix product.** Document-side BM25 weights are precomputed
into a SciPy CSR matrix, so scoring 17,000 queries against 17,000 examples is a
chunked sparse matmul plus a per-technique `np.maximum.reduceat`. The full
evaluation runs in seconds on a laptop CPU.

## Data

ATT&CK data is © The MITRE Corporation, used under the
[ATT&CK Terms of Use](https://attack.mitre.org/resources/legal-and-branding/terms-of-use/).
It is downloaded at run time, not stored in this repo.
