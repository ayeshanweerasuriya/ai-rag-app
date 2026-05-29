import ollama

def get_embedding(text: str, model: str = "nomic-embed-text") -> list:
    """
    Converts a string of text into a vector embedding completely locally using Ollama.
    """
    # Clean up text by replacing newlines
    text = text.replace("\n", " ")
    
    # Generate the embedding using your local Ollama server
    response = ollama.embed(
        model=model,
        input=text
    )
    
    # Ollama returns a list of embeddings; grab the first one
    return response["embeddings"][0]