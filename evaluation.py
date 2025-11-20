import json
import numpy as np
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu
from ragas.metrics import faithfulness, answer_relevancy
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA


# --------------------------------------------------
# LOAD TEST DATASET
# --------------------------------------------------
with open("test_dataset.json", "r") as f:
    test_data = json.load(f)["test_questions"]


# --------------------------------------------------
# CHUNKING OPTIONS
# --------------------------------------------------
chunk_sizes = {
    "small": (200, 300),
    "medium": (500, 600),
    "large": (800, 1000)
}

# --------------------------------------------------
# EMBEDDINGS + LLM
# --------------------------------------------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = Ollama(model="mistral")


def load_corpus():
    corpus_files = ["speech1.txt", "speech2.txt", "speech3.txt", "speech4.txt", "speech5.txt", "speech6.txt"]
    texts = []
    for file in corpus_files:
        with open(f"corpus/{file}", "r") as f:
            texts.append(f.read())
    return "\n".join(texts)


corpus_text = load_corpus()


# --------------------------------------------------
# METRIC FUNCTIONS
# --------------------------------------------------

def hit_rate(retrieved_docs, ground_truth_docs):
    """Returns 1 if GT doc found in retrieved list"""
    return int(any(doc in retrieved_docs for doc in ground_truth_docs))


def mean_reciprocal_rank(retrieved_docs, ground_truth_docs):
    """Return reciprocal rank"""
    for rank, doc in enumerate(retrieved_docs, 1):
        if doc in ground_truth_docs:
            return 1 / rank
    return 0


def precision_at_k(retrieved_docs, ground_truth_docs, k=3):
    top_k = retrieved_docs[:k]
    matches = sum(doc in ground_truth_docs for doc in top_k)
    return matches / k


# --------------------------------------------------
# MAIN CHUNKING-EVALUATION LOOP
# --------------------------------------------------

results = {}

for size_label, (min_c, max_c) in chunk_sizes.items():

    # VECTOR DB BUILDING
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_c, chunk_overlap=50)
    chunks = splitter.split_text(corpus_text)

    vectordb = Chroma.from_texts(chunks, embedding=embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    size_output = []
    print(f"Running evaluation for: {size_label}")

    for item in test_data:

        q = item["question"]
        gt = item["ground_truth"]
        sources = item["source_documents"]

        # GET ANSWER
        response = qa.invoke(q)
        answer = response["result"]

        # GET RETRIEVAL DOCS
        retrieved = [d.metadata.get("source", "unknown") for d in response['source_documents']]

        # METRICS
        hr = hit_rate(retrieved, sources)
        mrr = mean_reciprocal_rank(retrieved, sources)
        p_at_3 = precision_at_k(retrieved, sources)

        rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        rouge_l = rouge.score(answer, gt)['rougeL'].fmeasure

        cos = cosine_similarity(
            embeddings.embed_query(answer).reshape(1, -1),
            embeddings.embed_query(gt).reshape(1, -1)
        )[0][0]

        bleu = sentence_bleu([gt.split()], answer.split())

        # RAGAS METRICS
        faith = faithfulness(answer=answer, context=retrieved)
        relevance = answer_relevancy(question=q, answer=answer)

        size_output.append({
            "question_id": item["id"],
            "question": q,
            "answer": answer,
            "hit_rate": hr,
            "mrr": mrr,
            "precision@3": p_at_3,
            "rougeL": rouge_l,
            "cosine_similarity": cos,
            "bleu": bleu,
            "faithfulness": float(faith),
            "answer_relevance": float(relevance)
        })

    results[size_label] = size_output


with open("test_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Evaluation Completed.")
