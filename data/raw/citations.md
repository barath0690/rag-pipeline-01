# Citation Verification

## Why Verify Citations
Most RAG systems generate citations but never check whether the cited
source actually supports the claim attached to it. This system adds a
verification layer: after generation, every claim/citation pair is sent
to an LLM-as-judge, which confirms whether the cited chunk supports the
claim. Unsupported citations are flagged.

## Citation Coverage
Citation coverage is the percentage of claims in an answer whose
citations were verified as supported. This feeds directly into the
composite confidence score, weighted at 35%, alongside retrieval
confidence (40%) and answer completeness (25%).
