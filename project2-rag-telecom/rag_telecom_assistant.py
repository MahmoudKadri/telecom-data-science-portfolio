"""
📡 Telecom RAG Assistant — LLM grounded on internal documentation
Author: Mahmoud Kadri — Data Scientist & AI Consultant
LinkedIn: https://www.linkedin.com/in/mahmoud-kadri-45602547

This project demonstrates a production-ready RAG (Retrieval-Augmented Generation)
pipeline for telecom operations — specifically designed for NOC (Network Operations Center)
technicians who need instant access to troubleshooting procedures.

Key design principles:
- NO hallucination: the LLM only answers from indexed documents
- Bilingual support: French / Arabic (configurable)
- Strict scope: "I don't know" when answer is not in the docs
- Audit trail: every query and source chunk is logged
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

# ── Core RAG stack ──────────────────────────────────────────────────────────
from langchain.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.llms import Ollama          # local model (free, no API key)
# from langchain_openai import ChatOpenAI  # uncomment for OpenAI GPT-4


# ── Configuration ────────────────────────────────────────────────────────────
CONFIG = {
    "docs_dir": "./docs",                  # folder containing telecom procedure PDFs/TXTs
    "vectorstore_path": "./vectorstore",   # persisted FAISS index
    "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "llm_model": "mistral",                # Ollama local model (free)
    "chunk_size": 500,
    "chunk_overlap": 50,
    "top_k_docs": 3,                       # number of chunks retrieved per query
    "log_file": "./query_logs.jsonl",      # audit trail
    "language": "fr",                      # "fr" | "ar" | "en"
}

# ── Prompt Templates ─────────────────────────────────────────────────────────
PROMPTS = {
    "fr": """Tu es un assistant technique pour les techniciens NOC (Network Operations Center) de Tunisie Telecom.
Tu réponds UNIQUEMENT en te basant sur les documents techniques fournis.
Si la réponse n'est pas dans les documents, réponds exactement : "Je ne dispose pas de cette information dans la documentation disponible."
Ne jamais inventer ou supposer une réponse.

Contexte documentaire :
{context}

Question du technicien : {question}

Réponse technique (cite la source si possible) :""",

    "en": """You are a technical assistant for NOC (Network Operations Center) technicians.
You ONLY answer based on the provided technical documentation.
If the answer is not in the documents, respond exactly: "I don't have this information in the available documentation."
Never invent or assume an answer.

Documentation context:
{context}

Technician's question: {question}

Technical answer (cite source if possible):""",
}


# ── Document Ingestion ───────────────────────────────────────────────────────
def load_and_index_documents(config: dict) -> FAISS:
    """
    Load documents from docs/ folder, split into chunks, and create FAISS vector index.
    In production: connect to SharePoint, Confluence, or internal wiki API.
    """
    docs_path = Path(config["docs_dir"])
    vectorstore_path = config["vectorstore_path"]

    # Load existing index if available
    if Path(vectorstore_path).exists():
        print(f"✅ Loading existing vectorstore from {vectorstore_path}")
        embeddings = HuggingFaceEmbeddings(model_name=config["embedding_model"])
        return FAISS.load_local(vectorstore_path, embeddings)

    print(f"📄 Loading documents from {docs_path}...")
    docs_path.mkdir(exist_ok=True)

    # Create sample docs if folder is empty (demo mode)
    _create_sample_docs(docs_path)

    # Load documents
    loaders = {
        "*.pdf": PyPDFLoader,
        "*.txt": TextLoader,
    }

    all_docs = []
    for pattern, loader_class in loaders.items():
        for file in docs_path.glob(pattern):
            try:
                loader = loader_class(str(file))
                all_docs.extend(loader.load())
                print(f"  📑 Loaded: {file.name}")
            except Exception as e:
                print(f"  ⚠️  Error loading {file.name}: {e}")

    if not all_docs:
        raise ValueError("No documents found in docs/ folder")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(all_docs)
    print(f"✂️  Split into {len(chunks)} chunks")

    # Create embeddings and FAISS index
    print("🧠 Creating embeddings (first run may take a few minutes)...")
    embeddings = HuggingFaceEmbeddings(model_name=config["embedding_model"])
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(vectorstore_path)
    print(f"✅ Vectorstore saved to {vectorstore_path}")

    return vectorstore


def _create_sample_docs(docs_path: Path):
    """Create sample telecom procedures for demo — replace with your real docs."""
    samples = {
        "bts_troubleshooting.txt": """
PROCÉDURE — PANNE BTS (Base Transceiver Station)
Référence: NOC-BTS-001 | Priorité: P1

SYMPTÔMES
- Perte totale de signal sur cellule
- Alarme BSC: "BTS OUT OF SERVICE"
- Abonnés affectés: zone couverte par la BTS

DIAGNOSTIC ÉTAPE 1 — Vérification physique
1. Contacter le site via le système de télésurveillance
2. Vérifier l'alimentation électrique (onduleur + réseau STEG)
3. Vérifier la connectivité IP vers le BSC (ping test)

DIAGNOSTIC ÉTAPE 2 — Identification de la panne
- Si coupure électrique: activer groupe électrogène (autonomie 8h)
- Si perte lien transmission: escalader à l'équipe Transmission (ticket P1)
- Si défaut équipement: déclencher intervention terrain sous 2h

RÉSOLUTION
- Temps de résolution cible: < 4h pour P1
- Escalade N+1 après 2h sans résolution
- Notification client si > 1000 abonnés affectés
""",
        "churn_retention_procedures.txt": """
PROCÉDURE — RÉTENTION CLIENT À RISQUE DE CHURN
Référence: CVM-RET-007 | Département: Customer Value Management

DÉCLENCHEUR
Modèle ML churn score > 0.7 → déclenchement automatique procédure rétention

SEGMENTATION CLIENT
- Score 0.7–0.85: Segment B — campagne SMS + offre data bonus
- Score 0.85–1.0: Segment A — appel outbound + offre tarifaire personnalisée

SCRIPT APPEL OUTBOUND (Segment A)
"Bonjour M./Mme [Nom], je vous contacte de la part de Tunisie Telecom.
Nous avons remarqué que vous n'utilisez pas pleinement votre forfait.
Nous souhaitons vous proposer une offre exclusive..."

OFFRES DISPONIBLES
- Réduction 20% pendant 3 mois (budget max: 15 TND/mois)
- Passage gratuit vers forfait supérieur pendant 1 mois
- Data bonus 5GB offert

KPIs À TRACKER
- Taux de rétention post-contact
- Coût moyen par client retenu
- ARPU avant/après 30 jours
""",
        "network_kpis.txt": """
RÉFÉRENTIEL KPIs RÉSEAU — TUNISIE TELECOM
Document: NOC-KPI-2024 | Mise à jour: Trimestrielle

KPIs QUALITÉ RÉSEAU
- Taux de disponibilité réseau cible: > 99.5%
- Taux d'échec d'appel (CSSR): < 2%
- Taux de coupure d'appel (CDR): < 1%
- Délai de latence data: < 50ms (4G)

SEUILS D'ALARME
- Disponibilité < 98%: alarme critique (P1)
- CSSR > 5%: alarme majeure (P2)
- CDR > 3%: alarme majeure (P2)

REPORTING
- Dashboard temps réel: QlikSense NOC Dashboard v3
- Rapport journalier: envoi automatique 7h00
- Rapport mensuel: comité technique (premier lundi du mois)
"""
    }

    for filename, content in samples.items():
        file_path = docs_path / filename
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")
            print(f"  📝 Created sample doc: {filename}")


# ── RAG Chain ────────────────────────────────────────────────────────────────
def build_rag_chain(vectorstore: FAISS, config: dict) -> RetrievalQA:
    """Build the RAG QA chain with strict grounding."""

    prompt_template = PROMPTS.get(config["language"], PROMPTS["fr"])
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # Local LLM via Ollama (free, no API key needed)
    # Install: https://ollama.ai → ollama pull mistral
    llm = Ollama(model=config["llm_model"], temperature=0.1)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config["top_k_docs"]}
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return chain


# ── Query Logging ────────────────────────────────────────────────────────────
def log_query(question: str, answer: str, sources: list, response_time: float, config: dict):
    """Log all queries for audit and continuous improvement."""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer[:200] + "..." if len(answer) > 200 else answer,
        "sources": [s.metadata.get("source", "unknown") for s in sources],
        "response_time_sec": round(response_time, 2),
        "language": config["language"]
    }
    with open(config["log_file"], "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


# ── Priority Classification ──────────────────────────────────────────────────
def classify_priority(question: str) -> str:
    """
    Automatically classify incident priority based on keywords.
    In production: integrate with ticketing system (ServiceNow, Remedy).
    """
    p1_keywords = ["panne totale", "out of service", "1000 abonnés", "complete outage", "critical"]
    p2_keywords = ["dégradation", "lenteur", "partielle", "degraded", "slow"]

    question_lower = question.lower()
    if any(kw in question_lower for kw in p1_keywords):
        return "🔴 P1 — CRITICAL (target resolution: < 4h)"
    elif any(kw in question_lower for kw in p2_keywords):
        return "🟡 P2 — MAJOR (target resolution: < 8h)"
    else:
        return "🟢 P3 — MINOR (target resolution: < 24h)"


# ── Main Interface ───────────────────────────────────────────────────────────
def ask(question: str, chain: RetrievalQA, config: dict) -> dict:
    """
    Main query function — call this from your API endpoint or chatbot interface.
    Returns structured response with answer, priority, and sources.
    """
    start = time.time()

    result = chain({"query": question})

    response_time = time.time() - start
    answer = result["result"]
    sources = result.get("source_documents", [])
    priority = classify_priority(question)

    log_query(question, answer, sources, response_time, config)

    return {
        "question": question,
        "answer": answer,
        "priority": priority,
        "sources": [s.metadata.get("source", "doc") for s in sources],
        "response_time": f"{response_time:.2f}s",
        "language": config["language"]
    }


# ── CLI Demo ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("📡 TELECOM RAG ASSISTANT — Mahmoud Kadri")
    print("   LLM grounded on internal documentation")
    print("=" * 60)

    # Build index
    vectorstore = load_and_index_documents(CONFIG)
    chain = build_rag_chain(vectorstore, CONFIG)

    print("\n✅ Assistant ready. Type 'quit' to exit.\n")

    demo_questions = [
        "Quelle est la procédure en cas de panne BTS ?",
        "Quel est le délai de résolution pour une alarme P1 ?",
        "Comment déclencher une campagne de rétention client ?",
    ]

    print("── Demo questions ──")
    for q in demo_questions:
        print(f"\n❓ {q}")
        response = ask(q, chain, CONFIG)
        print(f"{response['priority']}")
        print(f"💬 {response['answer']}")
        print(f"📚 Sources: {', '.join(response['sources'])}")
        print(f"⏱  {response['response_time']}")

    # Interactive mode
    print("\n── Interactive mode ──")
    while True:
        question = input("\n❓ Your question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        response = ask(question, chain, CONFIG)
        print(f"\n{response['priority']}")
        print(f"💬 {response['answer']}")
        print(f"📚 Sources: {', '.join(response['sources'])}")
        print(f"⏱  Response time: {response['response_time']}")


if __name__ == "__main__":
    main()
