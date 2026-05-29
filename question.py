import faiss
import openai
import numpy as np
import os
import pickle 


try:
    client = openai.OpenAI()
except Exception as e:
    print(f"OpenAI client initialization failed: {e}. Please ensure your OPENAI_API_KEY environment variable is set.")
    exit()


INDEX_FILE = 'pdf_vector.index'
CHUNKS_FILE = 'pdf_chunks.pkl' 


try:
    index = faiss.read_index(INDEX_FILE)
except Exception as e:
    print(f"Error loading FAISS index '{INDEX_FILE}': {e}")
    print("Ensure you have run your vector creation script first.")
    exit()

try:
    with open(CHUNKS_FILE, 'rb') as f: 
        chunks = pickle.load(f)
    print(f"Loaded {len(chunks)} text chunks from {CHUNKS_FILE}.")
    if len(chunks) != index.ntotal:
        print(f"WARNING: Chunk count ({len(chunks)}) does not match vector count ({index.ntotal}). RAG may fail.")
except Exception as e:
    print(f"Error loading chunks from {CHUNKS_FILE}: {e}")
    print("Please ensure your vector creation script saves the 'chunks' list to 'pdf_chunks.pkl'.")
    exit()



def retrieve_context(query, k=3):
    """
    1. Embeds the user query using OpenAI's 'text-embedding-ada-002'.
    2. Searches the FAISS index for the top k most similar vectors.
    3. Returns the corresponding text chunks.
    """
    response = client.embeddings.create(
        input=query,
        model="text-embedding-ada-002"
    )
    query_embedding = np.array(response.data[0].embedding).astype('float32').reshape(1, -1)

    D, I = index.search(query_embedding, k)
    print(D)
    print(I)
    retrieved_chunks = [chunks[i] for i in I[0]]

    print(f"\nFound {k} relevant chunks (Indices: {I[0]}).")
    return "\n\n--- Retrieved Context ---\n\n" + "\n\n".join(retrieved_chunks)

def generate_rag_response(query, context):
    """
    Generates a final answer using the OpenAI Chat Model (GPT-3.5 Turbo)
    based on the retrieved context.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an intelligent, helpful RAG (Retrieval-Augmented Generation) assistant. "
                "Your task is to answer the user's query ONLY based on the CONTEXT provided below. "
                "If the context does not contain the answer, you MUST explicitly state that the answer is not available in the document."
            )
        },
        {
            "role": "user",
            "content": f"""
            CONTEXT:
            {context}

            USER QUERY:
            {query}

            Based ONLY on the CONTEXT provided above, answer the USER QUERY.
            """
        }
    ]

    response = client.chat.completions.create(
        model='gpt-3.5-turbo',
        messages=messages,
        temperature=0.0
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    print("\n--- OpenAI RAG System Initialized ---")
    while True:
        user_query = input("\nEnter your query (or type 'quit' to exit): \n> ")
        if user_query.lower() == 'quit':
            break

       
        context = retrieve_context(user_query, k=3)

        print("\nGenerating RAG Response with GPT-3.5 Turbo...")
        final_answer = generate_rag_response(user_query, context)

  
        print("\n" + "="*50)
        print("FINAL ANSWER")
        print("="*50)
        print(final_answer)
        print("="*50)