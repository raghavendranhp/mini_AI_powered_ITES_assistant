
# ITES AI Support Assistant

![Live Demo](live_demo.gif)

## Overview
This project is an intelligent, end-to-end AI customer support assistant built for Information Technology Enabled Services (ITES). It automatically categorizes incoming customer queries, retrieves the official company solution from a vector database, and uses a Large Language Model (LLM) to draft a polite, context-aware, and highly accurate response. 

The entire pipeline is exposed via a seamless FastAPI backend.

## Architecture

The system follows an advanced Retrieve-and-Generate (RAG) pipeline combined with a dedicated Transformer classification routing step:

```mermaid
graph TD
    A[Incoming Customer Query] --> B(FastAPI Endpoint)
    
    subgraph 1. Classification
    B --> C[TinyBERT Model]
    C --> D{Predicted Category}
    end
    
    subgraph 2. Retrieval
    B --> E[SentenceTransformer]
    E --> F[(FAISS Vector DB)]
    F --> G[Official KB Solution]
    end
    
    subgraph 3. Generation
    D --> H[Prompt Engineering]
    G --> H
    H --> I[Groq API: LLaMA-3.1 / Ollama: Gemma]
    end
    
    I --> J[Final Formatted AI Response]
```

## Models Chosen & Rationale

To balance high performance with local CPU efficiency, the following models were strategically selected:

* **Text Classification:** `prajjwal1/bert-tiny` (TinyBERT)
  * *Why:* Fulfills the requirement of using a Transformer-based classification architecture, but at only 17MB, it trains rapidly on a standard CPU without memory bottlenecks. It accurately classifies queries into Billing, Technical, General, or Complaint categories.
* **Vector Embeddings:** `all-MiniLM-L6-v2` (SentenceTransformers)
  * *Why:* A state-of-the-art, lightweight embedding model perfectly optimized for semantic search. It converts text to 384-dimensional vectors instantly, enabling lightning-fast FAISS similarity matching.
* **LLM Generation (Primary):** `llama-3.1-8b-instant` (via Groq API)
  * *Why:* Provides human-like conversational reasoning at blazing speeds. It strictly adheres to the provided system prompts to avoid hallucination while formatting the response based on the ticket category.
* **LLM Generation (Local Fallback):** `gemma` (via Ollama)
  * *Why:* Ensures the pipeline can run 100% offline and locally if cloud APIs are unavailable or if strict data privacy is required.

## Tech Stack
* **Framework:** FastAPI, Uvicorn
* **Machine Learning:** PyTorch, Hugging Face Transformers, SentenceTransformers
* **Database:** FAISS (Facebook AI Similarity Search), Pandas
* **LLM Integrations:** Groq Python SDK, Ollama Python SDK

## Setup & Installation

**1. Clone the repository and activate your environment**
```bash
# Activate your virtual environment
.\ites_env\Scripts\activate
```

**2. Set up environment variables**
Create a `.env` file in the root directory and add your Groq API key:
```text
GROQ_API_KEY=your_api_key_here
```

**3. Run the API Server**
```bash
python src/api.py
```

## Usage

Once the server is running, navigate to the automatic interactive documentation at:
**http://localhost:8000/docs**

Alternatively, test the endpoint via cURL or PowerShell:
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -Headers @{"Content-Type"="application/json"} -Body '{"query": "I was overcharged on my last invoice", "use_local_llm": false}'
```


