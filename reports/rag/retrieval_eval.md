# Retrieval evaluation

30 answerable questions from `eval/rag_eval_set.jsonl`, each with a gold document and page verified against the source PDF. A retrieved chunk counts if it is from the gold page. Hit@4 is what the LLM sees (final_k=4); reranking re-orders the top 10 candidates.

| Embedding model | Rerank | Hit@1 | Hit@3 | Hit@4 | Hit@10 | MRR@10 | ms/query | Chunks | Index time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sentence-transformers/all-MiniLM-L6-v2 | no | 0.500 | 0.633 | 0.667 | 0.867 | 0.605 | 204.7 | 2,088 | reused |
| sentence-transformers/all-MiniLM-L6-v2 | yes | 0.667 | 0.800 | 0.867 | 0.867 | 0.744 | 412.0 | 2,088 | reused |
| BAAI/bge-small-en-v1.5 | no | 0.633 | 0.833 | 0.833 | 0.933 | 0.735 | 50.5 | 2,088 | reused |
| BAAI/bge-small-en-v1.5 | yes | 0.733 | 0.867 | 0.900 | 0.933 | 0.808 | 415.3 | 2,088 | reused |

**Best (by Hit@4, then MRR):** `BAAI/bge-small-en-v1.5`, rerank=True.

## Questions with no relevant chunk in the top 10

**sentence-transformers/all-MiniLM-L6-v2, rerank=False**
- A05: After reporting an error by phone, can the consumer be asked to confirm it in writing, and how soon? (top result: cfpb_supervision-and-examination-manual_efta-exam-procedures-incl-remittances_2019-03.pdf p. 69)
- A17: Can a lender turn down someone who answers a prescreened offer but fails other criteria such as debt-to-income? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 107)
- A23: Which mortgage loans are excluded from the ability-to-repay requirement? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 154)
- A26: What happens to trailing interest if a credit card balance is paid in full within 30 days of the balance disclosure? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 364)

**sentence-transformers/all-MiniLM-L6-v2, rerank=True**
- A05: After reporting an error by phone, can the consumer be asked to confirm it in writing, and how soon? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 170)
- A17: Can a lender turn down someone who answers a prescreened offer but fails other criteria such as debt-to-income? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 330)
- A23: Which mortgage loans are excluded from the ability-to-repay requirement? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 316)
- A26: What happens to trailing interest if a credit card balance is paid in full within 30 days of the balance disclosure? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 364)

**BAAI/bge-small-en-v1.5, rerank=False**
- A08: Must initial account disclosures explain how to stop a recurring electronic payment? (top result: cfpb_supervision-and-examination-manual_efta-exam-procedures-incl-remittances_2019-03.pdf p. 33)
- A26: What happens to trailing interest if a credit card balance is paid in full within 30 days of the balance disclosure? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 302)

**BAAI/bge-small-en-v1.5, rerank=True**
- A08: Must initial account disclosures explain how to stop a recurring electronic payment? (top result: cfpb_supervision-and-examination-manual_efta-exam-procedures-incl-remittances_2019-03.pdf p. 45)
- A26: What happens to trailing interest if a credit card balance is paid in full within 30 days of the balance disclosure? (top result: cfpb_supervision-and-examination-manual_tila-exam-procedures_2021-10.pdf p. 364)
