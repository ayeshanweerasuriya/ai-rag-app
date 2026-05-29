import ollama

def generate_answer(question: str, retrieved_context: str) -> str:
    """
    Combines the user question and the retrieved document chunk into a prompt,
    then uses a local LLM to generate an accurate answer.
    """
    
    # Construct the RAG Prompt
    # We strictly instruct the model to use the provided background context
    prompt = f"""
    You are a helpful AI assistant. Answer the user's question based strictly on the provided background context. 
    If the answer cannot be found in the context, say "I don't have that information in my documents."

    ---
    BACKGROUND CONTEXT:
    {retrieved_context}
    ---

    USER QUESTION: {question}

    ANSWER:
    """
    
    # Send the prompt to your local llama3.2 instance
    response = ollama.generate(
        model="llama3.2:latest",
        prompt=prompt
    )
    
    return response["response"]