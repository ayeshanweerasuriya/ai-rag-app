import os
import faiss
import numpy as np

# A local file path to save our database so it persists on your hard drive
DB_DIR = "vectorstore/faiss_index"
INDEX_FILE = os.path.join(DB_DIR, "index.faiss")
METADATA_FILE = os.path.join(DB_DIR, "metadata.txt")

# Nomic-embed-text always outputs 768 dimensions
DIMENSION = 768 

def save_to_vector_store(chunks: list, embeddings: list):
    """
    Saves text chunks and their mathematical vectors into a local FAISS database.
    """
    # 1. Ensure the storage directory exists
    os.makedirs(DB_DIR, exist_ok=True)
    
    # 2. Convert your Python list of embeddings into a strict NumPy array (FAISS requirements)
    # FAISS expects float32 formatting
    vector_array = np.array(embeddings).astype('float32')
    
    # 3. Initialize or load a standard flat index (L2 distance calculation for similarity)
    index = faiss.IndexFlatL2(DIMENSION)
    index.add(vector_array)
    
    # 4. Save the FAISS index layout to your hard drive
    faiss.write_index(index, INDEX_FILE)
    
    # 5. FAISS only stores numbers, NOT text. We must save our raw text chunks 
    # to a sidecar metadata text file mapping exactly to the line numbers in FAISS.
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            # Replace inner newlines to keep exactly one text chunk per line
            cleaned_chunk = chunk.replace("\n", " ")
            f.write(f"{cleaned_chunk}\n")
            
    print(f" Successfully saved {index.ntotal} chunks to local FAISS store!")


def search_vector_store(query_embedding: list, k: int = 2) -> list:
    """
    Searches the FAISS store for the 'k' closest matching text chunks.
    """
    if not os.path.exists(INDEX_FILE) or not os.path.exists(METADATA_FILE):
        print("Error: Vector store does not exist yet. Please index documents first.")
        return []
        
    # 1. Read the saved FAISS index layout from disk
    index = faiss.read_index(INDEX_FILE)
    
    # 2. Format query vector into a 2D NumPy array
    query_array = np.array([query_embedding]).astype('float32')
    
    # 3. Search! 'D' contains distances, 'I' contains the exact line indices
    distances, indices = index.search(query_array, k)
    
    # 4. Read our text metadata file to pull the actual English strings
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        all_chunks = f.read().splitlines()
        
    # 5. Fetch the matching strings using the matched indices
    results = []
    for idx in indices[0]:
        if idx != -1 and idx < len(all_chunks):
            results.append(all_chunks[idx])
            
    return results