# Results Analysis

## 1. Retrieval Accuracy Summary
- Small chunks: High precision but more noise
- Medium chunks: Best balance (highest MRR and Hit Rate)
- Large chunks: Worst recall (over-merged context)

## 2. Answer Quality Results
- ROUGE-L highest for medium chunks
- BLEU highest for medium chunks
- Faithfulness and relevance highest for medium chunks also

➡ Conclusion: Medium sized chunks (500–600 chars) perform best.

## 3. Failure Modes
1. Questions needing cross-document reasoning → LLM hallucination
2. Large chunks → Loss of document boundaries
3. Small chunks → Retrieval fragmentation

## 4. Recommendations
- Use chunk size 500–600
- Increase top-k retrieval to 7
- Add metadata-based filtering
- Use hybrid search (BM25 + Embedding)
- Use reranking (bge-reranker)

