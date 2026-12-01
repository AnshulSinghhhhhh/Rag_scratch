
import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(text):
    r = requests.post(f'{OLLAMA}/api/embed', json={
        'model': EMBED_MODEL,
        'input': text
    })
    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    r = requests.post(f'{OLLAMA}/api/chat', json={
        "model": CHAT_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]

chunks = []
for file in Path("docs").glob("*.md"):
    chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]
chunk_vectors = embed(chunks)
print(f"Indexed {len(chunks)} chunks")

def retrieve(question,k=3):
    q= embed([question])[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors) * np.linalg.norm(q))
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]


while True:
    question = input("> ")
    context = "\n\n".join(retrieve(question))

    prompt = f"""
    Answer the question using only the context provided below.
    If the answer is not present in the context, say "I don't know based on the provided context."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    print("\n"+ask_llm(prompt)+"\n")
