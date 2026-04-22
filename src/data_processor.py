import os
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
import re 

# Path
BASE_DIR = Path(__file__).resolve().parent.parent
BOOK_DIR = BASE_DIR / "data" / "books"
EMB_DIR = BASE_DIR / "data" / "faiss"
EMB_DIR.mkdir(parents=True, exist_ok=True)

# embedding model
MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2" 

FAISS_INDEX_FILE = EMB_DIR / "faiss.index"
META_JSON_FILE = EMB_DIR / "metadata.json"

# metadata
ENRICHMENT_MAPPING = {
    "creanga_amintiri.txt": {"author": "Ion Creangă"},
    "creanga_harap_alb.txt": {"author": "Ion Creangă"},
    "caragiale_scrisoare.txt": {"author": "I.L. Caragiale"}
}

def clean_text(text: str) -> str:
    
    # delete noise
    text = re.sub(r'[\*\~\_\-\=]{3,}', ' ', text)
    
    # delete page number
    text = re.sub(r'\n+\s*\d+\s*\n+', ' ', text)
    
    # delete excessive punctuation 
    text = re.sub(r'\.{2,}', '.', text)
    
    return text

def load_and_chunk_documents():

    docs = []
    
    # Text Splitter - initialization
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,      
        chunk_overlap=200,    
        separators=["\n\n", "\n", " ", ""] 
    )

    print(f"Încărcarea documentelor din: {BOOK_DIR}")

    for filename in os.listdir(BOOK_DIR):
        if filename.endswith(".txt"):
            full_path = BOOK_DIR / filename
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception as e:
                print(f"Eroare la citirea {filename}: {e}.")
                continue

            # clean data
            cleaned_text = clean_text(text)

            # prepare for context_prefix - add author
            enrichment = ENRICHMENT_MAPPING.get(filename, {"author": "Autor Necunoscut"})
            author = enrichment.get('author', 'Autor necunoscut')
            context_prefix = f"Opera scrisă de {author}." + "\n" 
            
            # chunking
            chunks = splitter.split_text(cleaned_text) 
            
            # add chunks in docs list
            for i, chunk in enumerate(chunks):
                
                prefixed_chunk = context_prefix + chunk 
                
                docs.append({
                    "text": prefixed_chunk, 
                    "source": filename,
                    "author": author, 
                    "chunk_id": f"{filename}_{i}",
                    "chunk_len": len(chunk)
                })

    print(f"Număr total de fragmente (chunks) create: {len(docs)}")
    return docs

def build_index():
    #generate embeddings + faiss index
    docs = load_and_chunk_documents()
    if not docs:
        print("Nu s-au găsit fragmente. Oprire.")
        return

    texts = [d["text"] for d in docs]
    
    # load embedding model
    model = SentenceTransformer(MODEL_NAME)
    embedding_dim = model.get_sentence_embedding_dimension()

    # generate embeddings
    vectors = model.encode(
        texts, 
        show_progress_bar=True, 
        convert_to_numpy=True
    ).astype('float32') 

    # build faiss index
    index = faiss.IndexFlatL2(embedding_dim)
    index.add(vectors)
    
    # save index
    faiss.write_index(index, str(FAISS_INDEX_FILE))

    # save metadata
    with open(META_JSON_FILE, "w", encoding="utf-8") as out:
        json.dump(docs, out, ensure_ascii=False)

    print("-" * 50)
    print(f"Index FAISS salvat la: {FAISS_INDEX_FILE}")
    print(f"Metadate salvate la: {META_JSON_FILE}")
    print(f"Număr total de vectori indexați: {index.ntotal}")
    print("-" * 50)


if __name__ == "__main__":
    build_index()