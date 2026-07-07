# 🤖 Telecom RAG Assistant — LLM grounded on internal documentation

> **Production-ready RAG pipeline** for telecom NOC technicians — zero hallucination, bilingual FR/AR support

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.1-green)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-orange)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 Business Problem

NOC (Network Operations Center) technicians at telecom operators handle hundreds of alerts daily.  
Finding the right troubleshooting procedure in scattered documentation costs **critical minutes** during outages.

This assistant lets technicians ask questions in plain language and receive **exact procedures** from validated internal documents — with **zero hallucination**.

**Real-world context:** This architecture is based on a prototype I designed at Tunisie Telecom for operational documentation retrieval.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔒 **Anti-hallucination** | Strict RAG — only answers from indexed documents |
| 🌍 **Bilingual** | French / Arabic / English (configurable) |
| 🔴 **Priority classifier** | Auto-tags P1/P2/P3 based on incident keywords |
| 📋 **Audit trail** | Every query logged in JSONL for compliance |
| 💻 **Local LLM** | Runs with Ollama/Mistral — no API key required |
| 🔌 **API-ready** | Clean `ask()` function for REST API integration |

---

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
│   Query     │────▶│  FAISS Retriever │────▶│  LLM (RAG)  │
│   Input     │     │  (top-3 chunks)  │     │  Mistral    │
└─────────────┘     └──────────────────┘     └─────────────┘
                              │                      │
                    ┌─────────┴──────┐               │
                    │  Vector Index  │         ┌─────▼──────┐
                    │  (FAISS)       │         │  Grounded  │
                    └────────────────┘         │  Answer    │
                              │                └────────────┘
                    ┌─────────┴──────┐
                    │  Internal Docs │
                    │  PDF / TXT     │
                    └────────────────┘
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install Ollama + Mistral (free, local LLM)
```bash
# Install Ollama: https://ollama.ai
ollama pull mistral
```

### 3. Add your documents
```bash
mkdir docs/
# Add your PDF or TXT procedure files to docs/
# (Sample docs auto-generated on first run for demo)
```

### 4. Run the assistant
```bash
python rag_telecom_assistant.py
```

---

## 💬 Example Interactions

```
❓ Quelle est la procédure en cas de panne BTS ?

🔴 P1 — CRITICAL (target resolution: < 4h)
💬 En cas de panne BTS, voici la procédure à suivre :
   1. Vérifier l'alimentation électrique via télésurveillance
   2. Tester la connectivité IP vers le BSC (ping test)
   3. Si coupure électrique : activer le groupe électrogène
   📚 Source: bts_troubleshooting.txt
   ⏱  Response time: 1.23s

❓ How to trigger a customer retention campaign?

🟢 P3 — MINOR (target resolution: < 24h)
💬 Customer retention campaigns are triggered when the ML churn 
   model score exceeds 0.7...
   📚 Source: churn_retention_procedures.txt
```

---

## 🔧 Configuration

Edit `CONFIG` in `rag_telecom_assistant.py`:

```python
CONFIG = {
    "docs_dir": "./docs",           # Your procedures folder
    "llm_model": "mistral",         # or "llama2", "phi3"
    "language": "fr",               # "fr" | "ar" | "en"
    "top_k_docs": 3,                # chunks retrieved per query
}
```

---

## 📁 Project Structure

```
project2-rag-telecom/
│
├── rag_telecom_assistant.py    # Main RAG pipeline
├── requirements.txt            # Dependencies
├── README.md                   # This file
│
├── docs/                       # Your internal procedure documents
│   ├── bts_troubleshooting.txt
│   ├── churn_retention_procedures.txt
│   └── network_kpis.txt
│
├── vectorstore/                # Auto-generated FAISS index
└── query_logs.jsonl            # Audit trail (auto-generated)
```

---

## 🔌 REST API Integration (Flask example)

```python
from flask import Flask, request, jsonify
from rag_telecom_assistant import load_and_index_documents, build_rag_chain, ask, CONFIG

app = Flask(__name__)
vectorstore = load_and_index_documents(CONFIG)
chain = build_rag_chain(vectorstore, CONFIG)

@app.route('/ask', methods=['POST'])
def query():
    question = request.json.get('question', '')
    response = ask(question, chain, CONFIG)
    return jsonify(response)

# POST /ask {"question": "Procédure panne BTS ?"}
```

---

## 👤 Author

**Mahmoud Kadri** — Data Scientist & AI Consultant  
14+ years in telecom (Tunisie Telecom · IPSOS MENA)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/mahmoud-kadri-45602547)

*Available for freelance RAG/LLM and ML consulting projects.*
