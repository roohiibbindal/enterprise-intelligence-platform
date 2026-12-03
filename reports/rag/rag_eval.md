# RAG answer evaluation

Model `qwen3.5:2b` (ollama), prompt `rag-v1`, retrieval `BAAI/bge-small-en-v1.5` + rerank=True, 4 passages per question, temperature 0.0.

| Measure | Result |
| --- | ---: |
| Answerable questions answered correctly (all key facts) | 83% (25/30) |
| ... and supported by the cited passages | 83% |
| Answerable questions refused | 13% |
| ... when retrieval found the gold page (27 questions) | 11% |
| ... when retrieval missed it (3 questions) | 33% |
| Correct when retrieval found the gold page | 85% |
| Answers that cite the gold passage (when retrieved) | 96% |
| Unanswerable questions correctly refused | 100% (10/10) |
| Answers with no citation | 0 of 26 |
| Answers citing a passage that does not exist | 0 of 26 |
| Seconds per question (median / p90) | 15.7 / 19.6 |
| Generation speed (median tokens/s) | 10.2 |

Key-fact matching is automatic and lenient: it checks that the deciding fact is in the answer, not that every sentence is right. Read `rag_answers.md` before quoting these numbers.

## Not correct

- A08 (refused; gold page retrieved: False): Must initial account disclosures explain how to stop a recurring electronic payment?
- A16 (refused; gold page retrieved: True): What must an adverse action notice say about the credit bureau's role in the decision?
- A17 (key fact; gold page retrieved: True): Can a lender turn down someone who answers a prescreened offer but fails other criteria such as debt-to-income?
- A20 (refused; gold page retrieved: True): How long does a cardholder have to send a billing error notice?
- A23 (refused; gold page retrieved: True): Which mortgage loans are excluded from the ability-to-repay requirement?
