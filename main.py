from fastapi import FastAPI, Query
from utils.embeddings import get_embedding
from vectorstore.faiss_store import search_vector_store
from services.llm import generate_answer

# Initialize our web application
app = FastAPI(
    title="Local AI RAG System",
    description="A fully local Retrieval-Augmented Generation API powered by Ollama & FAISS"
)

@app.get("/")
def health_check():
    """Simple endpoint to verify our server is alive."""
    return {"status": "AI RAG system running"}

@app.get("/ask")
def ask_rag_system(question: str = Query(..., description="The question you want to ask your local documents")):
    """
    Web endpoint to ask questions. It handles the retrieval and 
    generation process seamlessly on the fly!
    """
    try:
        # 1. Turn the incoming question into an embedding vector
        query_vector = get_embedding(question)
        
        # 2. Retrieve the closest matching chunk from our FAISS store
        matched_chunks = search_vector_store(query_vector, k=1)
        
        if not matched_chunks:
            return {"error": "No relevant context found in your documents."}
            
        context = matched_chunks[0]
        
        # 3. Generate the response using our local Llama3.2 instance
        ai_response = generate_answer(question, context)
        
        # 4. Return everything cleanly as a structured JSON response
        return {
            "question": question,
            "retrieved_context": context,
            "answer": ai_response.strip()
        }
        
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}