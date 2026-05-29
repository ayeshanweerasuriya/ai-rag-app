# 1. Initialize a Fresh Virtual Environment: Create an isolated sandbox container to prevent package collisions across your system.
python -m venv .venv

# 2. Activate the (.venv) Environment: You must activate the sandbox before running package installations. Choose the command matching your operating system.
.venv\Scripts\activate.bat

# 3. Spin Up Your Local AI Engine (Ollama): Ensure your local model dependencies are downloaded and running in the background.

     # Pull down the dedicated semantic embedding model (768 dimensions)
     ollama pull nomic-embed-text

     # Pull down the generative LLM orchestrator
     ollama pull llama3.2:latest

# 4. Install Project Packages Safely: With your virtual environment active, install the necessary library ecosystem.
pip install fastapi uvicorn openai faiss-cpu numpy python-dotenv

# 5. Freeze Project Dependencies: Lock down the exact software versions you used so the environment can be perfectly recreated later.
pip freeze > requirements.txt

# 6. Create Your Environment Safeguards

     # Add to your root level .gitignore file:
     .venv/
     __pycache__/
     .env
     vectorstore/faiss_index/

# 5. Run the Development Server: Launch the live API gateway with hot-reloading active (the server automatically refreshes whenever code modifications are saved).

uvicorn main:app --reload

Interactive Verification Endpoints
     Base Endpoint Check: http://127.0.0.1:8000/

     RAG Inference Route: http://127.0.0.1:8000/ask?question=Your Query Here

     Interactive API Documentation: http://127.0.0.1:8000/docs (Fully automated Swagger UI to live-test execution layers).



# 🤖 Local AI RAG Application Boilerplate

A production-ready, modular boilerplate for building local Retrieval-Augmented Generation (RAG) applications using FastAPI, FAISS, and Ollama. This setup keeps all dependencies, vector indices, and data fully self-contained within the project folder.

---

## 📂 Project Directory Structure

```text
ai-rag-app/
 ├── .venv/               # Isolated Python virtual environment (Do not commit!)
 ├── requirements.txt     # Project dependencies and versions
 ├── .env                 # Environment variables / Private API keys
 ├── main.py              # Entry point: initializes FastAPI & endpoint routing
 ├── services/            # Core business logic & AI orchestration
 │    ├── __init__.py
 │    ├── llm.py          # Local LLM integration (Ollama / Llama 3.2)
 │    └── retrieval.py    # Query handling and vector store retrieval mapping
 ├── data/                # Ingestion data layers
 │    ├── documents/      # Source materials (place your sample.txt here)
 │    └── processed/      # Cleaned chunks or structural parsing (optional)
 ├── vectorstore/         # Vector Database configurations & local indices
 │    ├── __init__.py
 │    ├── faiss_store.py  # Local FAISS index read/write managers
 │    └── faiss_index/    # Generated local database directory (Auto-created)
 └── utils/               # Decoupled utility helper functions
      ├── __init__.py
      ├── ingestion.py    # Document loading strategies
      ├── chunking.py     # Text splitting parameters (Word/Token/Sentence based)
      └── embeddings.py   # Vector embedding generators (Ollama / Nomic)