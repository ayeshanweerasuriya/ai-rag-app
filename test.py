from utils.ingestion import load_document
from utils.chunking import chunk_text
from utils.embeddings import get_embedding
from vectorstore.faiss_store import save_to_vector_store, search_vector_store
from services.llm import generate_answer

# ===== PART 1: INDEXING PIPELINE =====
print("--- Starting Ingestion & Indexing Pipeline ---")
raw_text = load_document("data/documents/sample.txt")
text_chunks = chunk_text(raw_text, chunk_size=35) 

embeddings = []
for chunk in text_chunks:
    emb = get_embedding(chunk)
    embeddings.append(emb)

save_to_vector_store(text_chunks, embeddings)


# ===== PART 2: RETRIEVAL PIPELINE =====
print("\n--- Testing Retrieval (Semantic Search) ---")
user_query = "How do we fix hallucinations in models?"
print(f"User Question: '{user_query}'")

query_vector = get_embedding(user_query)
matched_chunks = search_vector_store(query_vector, k=1)


# ===== PART 3: GENERATION PIPELINE =====
print("\n--- Sending Context to Local Llama3.2 ---")
if matched_chunks:
    context = matched_chunks[0]
    print(f"Retrieved Context passed to LLM: \"{context}\"")
    
    # Let Llama process the prompt and formulate the answer
    ai_response = generate_answer(user_query, context)
    
    print("\n🤖 Final AI Response:")
    print(ai_response)
else:
    print("Could not retrieve relevant background information.")