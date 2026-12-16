# 🛡️ NetSentinel

### AI-Powered Network Intelligence & Threat Detection Platform

**Intelligent Threat Detection · Anomaly Analysis · AI-Assisted Security Investigation**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active_Development-success)

---

## ⚡ Overview

NetSentinel is an AI-powered network security platform designed to identify suspicious network traffic, detect potential cyber threats, and streamline security incident management.

It combines supervised machine learning, unsupervised anomaly detection, and backend APIs to build a foundation for intelligent security operations.

The long-term vision is to integrate a cybersecurity RAG knowledge base and an AI investigation agent.

## 🎯 Key Capabilities

| 🔍 Threat Detection | 🧠 Anomaly Detection |
|---|---|
| Network traffic classification | Isolation Forest |
| Normal vs. attack prediction | Unusual traffic detection |
| Attack probability estimation | Anomaly scoring |
| Risk-level assessment | Secondary detection signals |

| 🚨 Incident Management | 🤖 AI Investigation — Planned |
|---|---|
| Automatic incident creation | Cybersecurity RAG |
| Incident tracking | Context-aware investigation |
| Severity classification | Root-cause hypotheses |
| Status updates and filtering | Defensive recommendations |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Network Traffic Dataset"] --> B["Data Ingestion & Validation"]
    B --> C["Data Processing & Feature Engineering"]
    C --> D["Preprocessing Pipeline"]
    D --> E["Machine Learning Detection"]
    E --> F["Random Forest Classifier"]
    E --> G["Isolation Forest"]
    F --> H["Detection Service"]
    G --> H
    H --> I["Risk Assessment"]
    I --> J["Incident Management"]
    J --> K["FastAPI Backend"]
    K --> L["Streamlit Dashboard - Planned"]
    J -.-> M["RAG Knowledge Base - Planned"]
    M -.-> N["AI Investigation Agent - Planned"]
```

## 🧰 Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Backend API | FastAPI, Uvicorn |
| Database | SQLite, SQLAlchemy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Future RAG | FAISS, Hugging Face Transformers, PyTorch |
| Future Agent | Ollama, Mistral, LangGraph |
| Version Control | Git, GitHub |

## 📊 Dataset & Model Performance

### UNSW-NB15 Dataset

| Dataset Information | Value |
|---|---:|
| Training records | 175,341 |
| Testing records | 82,332 |
| Original features | 45 |
| Classification | Normal / Attack |

### Random Forest — Official Test Results

![Accuracy](https://img.shields.io/badge/Accuracy-91.04%25-blue?style=for-the-badge)
![Precision](https://img.shields.io/badge/Precision-88.21%25-purple?style=for-the-badge)
![Recall](https://img.shields.io/badge/Recall-96.65%25-success?style=for-the-badge)
![F1 Score](https://img.shields.io/badge/F1_Score-92.24%25-orange?style=for-the-badge)
![ROC AUC](https://img.shields.io/badge/ROC--AUC-98.43%25-red?style=for-the-badge)

| Metric | Score |
|---|---:|
| Accuracy | 91.04% |
| Precision | 88.21% |
| Recall | 96.65% |
| F1-Score | 92.24% |
| ROC-AUC | 98.43% |

*Results are from the UNSW-NB15 benchmark test dataset. They do not establish performance on live production traffic.*

### Detection Models

| Model | Purpose | Role |
|---|---|---|
| Random Forest | Supervised attack classification | Primary |
| Isolation Forest | Unsupervised anomaly detection | Secondary |

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/api/status` | Application status |
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/predict` | ML prediction |
| POST | `/api/v1/detect` | Combined detection |
| GET | `/api/v1/incidents/` | List incidents |
| POST | `/api/v1/incidents/` | Create incident |
| GET | `/api/v1/incidents/statistics` | Incident statistics |
| GET | `/api/v1/incidents/filter` | Filter incidents |
| GET | `/api/v1/incidents/paginated` | Paginated incidents |
| PATCH | `/api/v1/incidents/{incident_id}/status` | Update incident status |

**API Documentation:** Run the backend and visit `http://127.0.0.1:8000/docs`.

## 📂 Project Structure

```text
NetSentinel/
├── backend/
│   ├── api/
│   ├── core/
│   ├── database/
│   ├── ingestion/
│   ├── models/
│   ├── processing/
│   ├── schemas/
│   └── services/
├── dashboard/
│   └── pages/
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── knowledge_base/
├── artifacts/
│   ├── models/
│   └── vector_store/
├── scripts/
├── tests/
├── logs/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/netsentinel.git
cd netsentinel
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate it (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment

Create a `.env` file using `.env.example` as a reference.

### 6. Start the backend

```bash
python -m uvicorn backend.main:app --reload
```

- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs

*Note: Dataset files and trained model artifacts are not included in the repository. Download the required datasets and generate compatible model artifacts before using detection endpoints.*

## 🗺️ Development Roadmap

- [x] Project architecture and environment setup
- [x] Dataset ingestion and validation
- [x] Exploratory data analysis
- [x] Feature engineering and selection
- [x] Data preprocessing pipeline
- [x] Random Forest model training
- [x] Isolation Forest anomaly detection
- [x] Model evaluation and comparison
- [x] FastAPI prediction and detection APIs
- [x] Incident management system
- [x] Automatic incident creation
- [ ] Cybersecurity RAG knowledge base
- [ ] AI-powered incident investigation agent
- [ ] Advanced incident intelligence
- [ ] Interactive Streamlit dashboard
- [ ] End-to-end evaluation and testing
- [ ] Deployment and monitoring

## 🔮 Future Vision

NetSentinel aims to evolve into an intelligent security operations assistant.

The planned AI investigation agent will:

1. Retrieve incident information.
2. Analyze ML detection results.
3. Search cybersecurity documentation using RAG.
4. Generate evidence-based investigation summaries.
5. Suggest possible root causes and defensive actions.
6. Keep human analysts in control of consequential actions.

## 🔐 Project Scope & Responsible Use

- Version 1 uses public datasets and synthetic data.
- It does not monitor live networks.
- It does not execute security actions on real infrastructure.
- Model performance must be independently evaluated before production use.
- Future integrations will focus on authorized defensive security workflows.

---

### Building intelligent systems for safer networks.

*Developed as an AI/ML engineering portfolio project.*
