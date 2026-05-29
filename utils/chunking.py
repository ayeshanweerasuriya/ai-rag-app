def chunk_text(text: str, chunk_size: int = 20) -> list:
    """
    Splits text by whole words instead of characters so we don't break words or sentences.
    chunk_size here represents the maximum number of WORDS per chunk.
    """
    # Split the raw text into individual words
    words = text.split()
    chunks = []
    
    # Loop through the words list grouping them by your chunk_size
    for i in range(0, len(words), chunk_size):
        chunk_words = words[i:i + chunk_size]
        # Re-join them with clean spaces
        chunks.append(" ".join(chunk_words))
        
    return chunks