# IR-System

> **A Service-Oriented Information Retrieval System built with Python, FastAPI, and Streamlit**

**Damascus University**
**Faculty of Information Technology Engineering**
**Course:** Information Retrieval (2026)

**Developed by**

* Dalaa Bou Hadour
* Kinda Nassif

---

# Overview

IR-System is a complete Service-Oriented Information Retrieval (IR) platform developed as a university project for the Information Retrieval course at Damascus University.

The system follows a **Microservices (SOA)** architecture where each major task is implemented as an independent FastAPI service. The project supports traditional lexical retrieval, semantic retrieval using dense embeddings, hybrid retrieval models, query refinement techniques, evaluation metrics, and an interactive Streamlit web interface.

The system currently supports two benchmark datasets:

* ANTIQUE
* BEIR / Quora

---

# Main Features

* Service-Oriented (SOA) architecture
* RESTful APIs using FastAPI
* Interactive Streamlit web interface
* Automatic dataset downloading
* Text preprocessing pipeline
* TF-IDF retrieval
* BM25 retrieval
* Dense Embedding retrieval (Sentence Transformers + FAISS)
* Hybrid Serial Retrieval
* Hybrid Parallel Retrieval
* Query Refinement

  * Spell Correction
  * Synonym Expansion
  * Pseudo-Relevance Feedback
  * History-based Query Weighting
* Index Management
* Evaluation Dashboard
* Multiple evaluation metrics
* Support for multiple embedding models

---

# System Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend (8501)                      │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
                          HTTP REST API
                               │
                     ┌─────────▼─────────┐
                     │ API Gateway 8000  │
                     └───┬────┬────┬─────┘
                         │    │    │
     ┌───────────────────┘    │    └───────────────────────┐
     ▼                        ▼                            ▼

Preprocessing        Retrieval Service         Query Refinement
Service              (TF-IDF / BM25 /          Service
                     Embedding / Hybrid)

          Indexing Service           Ranking & Evaluation
```

Each service is completely independent and communicates using HTTP REST APIs.

---

# Technology Stack

| Category             | Technologies          |
| -------------------- | --------------------- |
| Language             | Python 3.10+          |
| Backend              | FastAPI               |
| Frontend             | Streamlit             |
| Machine Learning     | Sentence Transformers |
| Dense Search         | FAISS                 |
| Sparse Search        | Scikit-learn          |
| BM25                 | rank-bm25             |
| NLP                  | NLTK                  |
| Spell Correction     | pyspellchecker        |
| Serialization        | Joblib / Pickle       |
| Scientific Computing | NumPy, SciPy          |

---

# Supported Datasets

| Dataset      | Documents | Queries |
| ------------ | --------: | ------: |
| ANTIQUE      |   403,666 |     200 |
| BEIR / Quora |   522,931 |  10,000 |

The datasets are downloaded automatically using the **ir_datasets** package.

---

# Retrieval Models

## TF-IDF

Vector Space Model using TF-IDF weighting with cosine similarity.

---

## BM25

Probabilistic retrieval using the Okapi BM25 ranking function with configurable parameters.

---

## Embedding Retrieval

Semantic retrieval using Sentence Transformers and FAISS.

Supported models:

* all-MiniLM-L6-v2
* all-mpnet-base-v2

---

## Hybrid Serial

1. BM25 retrieves candidate documents.
2. Sentence Transformers re-rank the candidates using semantic similarity.

---

## Hybrid Parallel

Runs multiple retrieval models simultaneously:

* TF-IDF
* BM25
* Embedding

Results are combined using:

* Reciprocal Rank Fusion (RRF)
* Linear Score Fusion

---

# Query Refinement

The system supports several query refinement techniques.

## Spell Correction

Automatically corrects misspelled query terms.

Example:

```
machne learnng

↓

machine learning
```

---

## Synonym Expansion

Uses WordNet to enrich the query with semantic synonyms.

---

## Pseudo-Relevance Feedback (PRF)

Extracts important terms from the top-ranked retrieved documents and expands the query.

---

## History-based Weighting

Utilizes previous search history to improve future retrieval.

---

# Evaluation

The system evaluates retrieval quality using standard Information Retrieval metrics.

Implemented metrics:

* MAP
* Recall
* Precision@10
* nDCG
* nDCG@10

Evaluation can be performed on the complete dataset using:

```
py scripts/run_evaluation.py --dataset antique
```

Results are automatically stored inside:

```
results/eval_results.json
```

---

# Project Structure

```
IR-System/

│
├── frontend/
│
├── services/
│   ├── api_gateway/
│   ├── preprocessing_service/
│   ├── indexing_service/
│   ├── retrieval_service/
│   ├── ranking_evaluation_service/
│   └── query_refinement_service/
│
├── shared/
│
├── scripts/
│
├── data/
│
├── indexes/
│
├── results/
│
├── requirements.txt
│
├── start_services.py
│
└── README.md
```

---

# Installation

## 1. Clone the repository

```bash
git clone <repository-url>
cd IR-System
```

---

## 2. Install dependencies

```powershell
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu

py -m pip install -r requirements.txt
```

---

## 3. Download datasets

```powershell
py scripts/download_datasets.py
```

---

## 4. Start all services

```powershell
py start_services.py
```

Services started:

* API Gateway
* Preprocessing Service
* Indexing Service
* Retrieval Service
* Ranking & Evaluation Service
* Query Refinement Service
* Streamlit Frontend

---

## 5. Build indexes

Example:

```powershell
py scripts/build_indexes.py --dataset antique --models tfidf,bm25,embedding
```

or

```powershell
py scripts/build_indexes.py --dataset beir-quora --models tfidf,bm25
```

---

## 6. Launch the frontend

```
http://localhost:8501
```

---

# REST API

| Service              | Port |
| -------------------- | ---- |
| API Gateway          | 8000 |
| Preprocessing        | 8001 |
| Indexing             | 8002 |
| Retrieval            | 8003 |
| Ranking & Evaluation | 8004 |
| Query Refinement     | 8005 |
| Streamlit            | 8501 |

Swagger Documentation:

```
http://localhost:8000/docs
```

---

# Screenshots

The following screenshots can be added later:

* Home Page
* Search Interface
* Query Refinement
* Index Management
* Evaluation Dashboard
* System Architecture

---

# Future Improvements

Possible future enhancements include:

* Learning-to-Rank models
* Neural reranking using Cross-Encoders
* GPU acceleration
* Multi-language retrieval
* Elasticsearch integration
* Docker deployment
* Kubernetes orchestration
* User authentication
* Search analytics dashboard

---

# Dataset Sources

ANTIQUE

https://ir-datasets.com/antique.html

BEIR

https://ir-datasets.com/beir.html

---

# License

This project was developed for academic purposes as part of the Information Retrieval course at Damascus University.

---

# Acknowledgements

Special thanks to:

* Damascus University
* Information Retrieval Course
* FastAPI
* Streamlit
* FAISS
* Sentence Transformers
* ir_datasets
* NLTK
* Scikit-learn

---

# Authors

**Dalaa Bou Hadour**

**Kinda Nassif**

Damascus University

2026
