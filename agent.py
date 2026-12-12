"""2023 Voice Referendum: data-based tool-using LLM agent.
Run: python agent.py --demo
     python agent.py --question "Why did the Voice referendum fail?"  (requires OPENAI_API_KEY)
"""
from pathlib import Path
import argparse, hashlib, math, os, re

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "documents"
DB = ROOT / "chroma_db"
COLLECTION = "indigenous_constitutional_v3"

# Local, deterministic hashed bag-of-words embeddings: no download/API needed.
# Suitable for a small English teaching example, not high-quality semantic search.
DIM = 384

def embed(text):
    vector = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(word.encode()).digest()
        idx = int.from_bytes(digest[:4], "big") % DIM
        sign = 1 if digest[4] % 2 else -1
        vector[idx] += sign
    norm = math.sqrt(sum(x*x for x in vector)) or 1
    return [x/norm for x in vector]

def load_database():
    import chromadb

    DB.mkdir(exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(DB)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )

    # Search all country subfolders
    files = sorted(DOCS.rglob("*.txt"))

    if not files:
        raise RuntimeError("No documents found.")

    ids = []
    texts = []
    metas = []

    for f in files:

        country = f.parent.name

        content = f.read_text(encoding="utf-8")

        chunks = [
            x.strip()
            for x in content.split("\n\n")
            if x.strip()
        ]

        for i, chunk in enumerate(chunks):

            ids.append(
                f"{country}_{f.stem}_{i}"
            )

            header = content.split("\n\n")[0]

texts.append(
    header + "\n\n" + chunk
)

            metas.append({
                "country": country,
                "source": f.name,
                "path": str(f.relative_to(DOCS))
            })

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metas,
        embeddings=[embed(t) for t in texts]
    )

    print("Database ready:", collection.count())

    return collection

def search_documents(
    collection,
    query,
    k=5,
    country=None
):

    options = {}

    if country and country != "all":
        options["where"] = {
            "country": country
        }

    available = collection.get(
        include=[],
        **options
    )

    count = len(available["ids"])

    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[embed(query)],
        n_results=min(k, count),
        include=[
            "documents",
            "metadatas",
            "distances"
        ],
        **options
    )

    hits = []

    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        hits.append({
            "country": meta["country"],
            "source": meta["path"],
            "text": doc,
            "distance": round(float(distance), 3)
        })

    return hits

def demo_agent(collection, question):
    """Offline agent demonstration: rule-based decision loop, NOT an LLM."""
    print("[MODE] Offline demonstration (rule-based agent, not LLM)")
    print(f"[INPUT] {question}")
    print("[DECISION] Need evidence -> call search_documents")
    hits = search_documents(collection, question)
    # One additional targeted search when question combines results and rules.
    if any(w in question.lower() for w in ("why", "fail", "reject", "majority")):
        print("[DECISION] Check constitutional voting requirements")
        more = search_documents(collection, "double majority national majority four states constitutional referendum", 2)
        seen={h['source']+h['text'] for h in hits}
        hits += [h for h in more if h['source']+h['text'] not in seen]
    print("[OUTPUT] Evidence excerpts (offline mode does not generate an LLM answer):")
    for h in hits:
        print(f"\nSOURCE: {h['source']}\n{h['text']}")
    print("\n[END] Tool calls and evidence shown above.")

def llm_agent(collection, question):
    """Real LLM agent loop: model chooses retrieval calls and may call repeatedly."""
    if not os.getenv("OPENAI_API_KEY"): 
        raise RuntimeError("OPENAI_API_KEY not set. Run --demo without a key, or set the key for LLM mode.")
    from openai import OpenAI
    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", "gpt-6.1-terra")
    tools = [{"type":"function", "function":{"name":"search_documents", "description":"Search the local 2023 Australian Voice referendum document database for evidence. Use this to verify factual claims. You may call it more than once with different queries.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"Short focused search query"}},"required":["query"],"additionalProperties":False}}}]
    messages=[{"role":"system","content":"You are a careful research agent on Australia's 2023 Indigenous Voice referendum. Search the local documents before making factual claims. You may search multiple times. Cite retrieved filenames in your answer. If evidence is missing, say so; do not invent facts. Distinguish referendum results from political interpretations."},{"role":"user","content":question}]
    print(f"[INPUT] {question}\n[AGENT] Model: {model}")
    evidence = []
    for step in range(1,7):
        response=client.chat.completions.create(model=model,messages=messages,tools=tools,tool_choice="auto",reasoning_effort="none")
        msg=response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        calls=msg.tool_calls or []
        print(f"[AGENT STEP {step}] Tool calls: {len(calls)}")
        if not calls:
            print("\n[FINAL ANSWER]\n"+(msg.content or "No response generated."))
            return {"answer": msg.content or "No response generated.", "evidence": evidence}
        import json
        for call in calls:
            if call.function.name != "search_documents":
                raise RuntimeError("Unexpected tool requested")
            query=json.loads(call.function.arguments)["query"]
            hits=search_documents(collection, query)
            evidence.extend(h for h in hits if h not in evidence)
            messages.append({"role":"tool","tool_call_id":call.id,"content":json.dumps(hits,ensure_ascii=False)})
    print("[STOP] Reached six agent steps; stopping to avoid an infinite loop.")
    return {"answer": "The agent reached its search limit without a final answer.", "evidence": evidence}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--demo",action="store_true",help="Offline demonstration without API key")
    parser.add_argument("--question",default="Why was the 2023 Voice referendum rejected?")
    args=parser.parse_args()
    collection=load_database()
    if args.demo: demo_agent(collection,args.question)
    else: llm_agent(collection,args.question)

if __name__=="__main__": main()
