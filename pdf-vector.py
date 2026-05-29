import faiss
import openai
import PyPDF2
import numpy as np
import pickle
import os


client = openai.OpenAI()
def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        no_of_pages=len(reader.pages)
        page_text=[]
        for page_num,t in enumerate(reader.pages):
            text=t.extract_text()
            page_text.append({
                'text':text,
                'page_number':page_num
            })
        final_text="".join([p['text'] for p in page_text])
    print(f"Extracted text from {no_of_pages} pages.")
    print(f"Total characters extracted: {len(final_text)}")
    print(f"Average characters per page: {len(final_text)/no_of_pages}")
    chunks = []
    chunk_metaData = []
    for i in range(0, len(final_text), 400):
      chunks.append(final_text[i:i+500])
      estimated_pages = min((i//(len(final_text)/no_of_pages))+1 , no_of_pages)
      chunk_metaData.append({
            'start': i,
            'estimated_page': estimated_pages
        })
    embeddings = []
    for i,chunk in enumerate(chunks):
       print(f"Processed chunk {i+1}/{len(chunks)}")
       response = client.embeddings.create(
           input=chunk,model="text-embedding-ada-002"
       )
       embeddings.append(response.data[0].embedding)
    print("Fiass index creation started.")
    embeddings_np = np.array(embeddings).astype('float32')
    index = faiss.IndexFlatIP(1536)
    index.add(embeddings_np)
    faiss.write_index(index, 'pdf_vector.index')
    with open('pdf_chunks.pkl', 'wb') as f:
        pickle.dump(chunks, f)
    print("Saved text chunks to pdf_chunks.pkl")
    return chunks, embeddings
    
if __name__ == "__main__":
    pdf_path = 'doc.pdf'
    chunks, embeddings = extract_text_from_pdf(pdf_path)