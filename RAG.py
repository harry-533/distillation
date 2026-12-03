import pdfplumber
import pandas as pd
import requests
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
from questions import assessment_questions
import time

MODELS = {
    "Gemma 3 12B IT": "google.gemma-3-12b-it", "Claude Sonnet 4.6": "anthropic.claude-sonnet-4-6", "DeepSeek V3.2": "deepseek.v3.2",
    "Mistral Large 3": "mistral.mistral-large-3-675b-instruct", "Llama 3 70B": "meta.llama3-70b-instruct-v1:0"
    }

def extract_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)
    
def embed_cohere(texts, input_type="search_document", batch_size=90, retries=5):
    model_id = "eu.cohere.embed-v4:0"
    url = f"https://bedrock-runtime.eu-west-2.amazonaws.com/model/{model_id}/invoke"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {BEDROCK_API_KEY}"
    }

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        payload = {
            "texts": batch,
            "input_type": input_type,
            "embedding_types": ["float"]
        }
        for attempt in range(retries):
            try:
                r = requests.post(url, json=payload, headers=headers)
                all_embeddings.extend(r.json()["embeddings"]["float"])
                break
            except:
                if attempt < retries - 1:
                    time.sleep(5)
                else:
                    raise
    return np.array(all_embeddings)

standard_text = extract_text("standard.pdf")

folder_path = Path("user_docs")
user_docs_combined = ""
for file in folder_path.glob("*.pdf"):
    doc = extract_text(file)
    user_docs_combined += f"\n\n{doc}"

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) 
            for i in range(0, len(words), chunk_size - overlap)]

standard_chunks = chunk_text(standard_text)
standard_embeddings = embed_cohere(standard_chunks)

user_chunks = chunk_text(user_docs_combined)
user_embeddings = embed_cohere(user_chunks)

def retrieve(question, embeddings, chunks, top_k=4):
    q_emb = embed_cohere([question], input_type="search_query")
    scores = cosine_similarity(q_emb, embeddings)[0]
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_idx]

def ask_llm(question, standard_context, user_doc_context, MODEL):
    prompt = f"""You are evaluating whether a user document satisfies requirements from a railway cybersecurity standard (BSI).

    RELEVANT STANDARD EXCERPTS:
    {standard_context}

    USER DOCUMENTATION (being evaluated):
    {user_doc_context}

    QUESTION: {question}

    First answer one of the following options on the first line, Compliant, Partially Compliant, Non-Compliant, Unconfirmed, Not Applicable.
    Then provide an explanation citing specific evidence from the user documentation."""
    
    payload = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}]
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {BEDROCK_API_KEY}"
    }
    url = f"https://bedrock-runtime.eu-west-2.amazonaws.com/model/{MODEL}/converse"

    try:
        r = requests.post(url, json=payload, headers=headers)
        return r.json()["output"]["message"]["content"][0]["text"]
    except:
        return "ERROR"

results = []
for model_name, model in MODELS.items():
    print(model_name)
    results.append({
        "question": f"{model_name}",
        "summarised_output": "",
        "full_answer": ""
    })
    for q in assessment_questions:
        retrieved_std_chunks = retrieve(q, standard_embeddings, standard_chunks)
        std_context = "\n\n---\n\n".join(retrieved_std_chunks)
        retrieved_user_chunks = retrieve(q, user_embeddings, user_chunks)
        user_context = "\n\n---\n\n".join(retrieved_user_chunks)

        answer = ask_llm(q, std_context, user_context, model)
        if answer == "ERROR":
            answer = ask_llm(q, std_context, user_context, model)
        text = answer.split("\n")
        summary = text[0]
        explanation = "\n".join(text[1:]) if len(text)>1 else "ERROR"
        results.append({"question": q, "summarised_output": summary, "full_answer": explanation})
        print(f"Q: {q}\nA: {summary}\n")

    results.append({
        "question": "",
        "summarised_output": "",
        "full_answer": ""
    })

df_out = pd.DataFrame(results)
df_out.to_excel("rag_results2.xlsx", index=False)