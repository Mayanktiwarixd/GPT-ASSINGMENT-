# AmbedkarGPT RAG Evaluation

## How to Run Evaluation

1. Install requirements:
   pip install -r requirements.txt

2. Build corpus folder:
   Add all 6 speech files inside /corpus/

3. Run evaluation:
   python evaluation.py

4. Output:
   - test_results.json
   - results_analysis.md

## Tools Used
- LangChain
- ChromaDB
- Sentence Transformers
- Ollama (Mistral 7B)
- RAGAS
- ROUGE, BLEU, Cosine Similarity
