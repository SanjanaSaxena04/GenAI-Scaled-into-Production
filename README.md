# GenAI Scaled into Production

A production-grade Generative AI solution built to handle multi-format document ingestion, semantic search, and secure LLM interaction with observability, guardrails, and cost efficiency in mind.

## 🚀 Overview

This project demonstrates how to develop and scale GenAI solutions into production environments by integrating a modular RAG (Retrieval-Augmented Generation) architecture. It supports ingestion of PDFs, DOCX, TXT, and PPTX files, converts them into vector embeddings using Hugging Face, and stores them in a Qdrant vector store. The system enables semantic search and fast LLM inference through Groq API, while incorporating robust guardrails and observability mechanisms.

## 🧩 Key Features

- 📄 Multi-format document upload (PDF, DOCX, TXT, PPTX)
- 🧠 Embedding generation using HuggingFace models
- 🔎 Semantic search using Qdrant vector store
- ⚡ Fast and cost-efficient LLM inference via Groq API
- 🔒 Guardrails to prevent prompt injection and API abuse
- 📊 Token cost tracking and performance observability
- 🧱 Modular architecture using open-source components

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Backend**: Python
- **LLM**: Groq API (LLaMA3)
- **Vector Store**: Qdrant
- **Embeddings**: HuggingFace
- **Prompt Orchestration**: LangChain
- **Security & Guardrails**: Prompt sanitization, input filtering

  
## 🧪 How to Run Locally

1. **Clone the repository**
bash
git clone https://github.com/SanjanaSaxena04/GenAI-Scaled-into-Production.git
cd GenAI-Scaled-into-Production

2. **Set up your Environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

3. **Install Dependencies
pip install -r requirements.txt

4. **Add your secrets to .env
GROQ_API_KEY=your_key_here
QDRANT_URL=http://localhost:6333

5. **Run the app
streamlit run app.py

##📊 Observability & Guardrails
Token usage and response times are logged

Input-level guardrails to detect secrets, PII, or malicious inputs

API error handling and failover support

📌 Future Improvements
Integration with OpenTelemetry for deeper observability

Support for additional LLM providers

Role-based access for multi-user deployments

📜 License
This project is licensed under the MIT License.


## 📁 Folder Structure

