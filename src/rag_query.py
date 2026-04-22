import os
import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from typing import List, Dict, Any

# import Hugging Face components for Reranking
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Import Gemini SDK 
from google import genai
from google.genai.types import GenerateContentConfig

# -api config
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Cheia GEMINI_API_KEY nu este setată în fișierul .env")

BASE_DIR = Path(__file__).resolve().parent.parent
EMB_DIR = BASE_DIR / "data" / "faiss"
FAISS_INDEX_FILE = EMB_DIR / "faiss.index"
META_JSON_FILE = EMB_DIR / "metadata.json"

#embedding model
MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"

# reranking model (Cross-Encoder Multilingv)
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2" 
#RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  
RERANKER_TOP_K = 5 

# gemini model
GEMINI_MODEL = "gemini-2.5-flash"
#GEMINI_MODEL = "gemini-2.5-flash-lite"

class RagRetriever:
    """Clasa care gestionează încărcarea indexului FAISS și căutarea vectorială."""
    def __init__(self):
        print("Încărcarea sistemului RAG...")
        
        # initialization of the embedding model
        self.embedder = SentenceTransformer(MODEL_NAME)
        
        # load faiss index
        if not FAISS_INDEX_FILE.exists():
            raise FileNotFoundError(f"Indexul FAISS nu a fost găsit la: {FAISS_INDEX_FILE}. Rulați data_processor.py.")
        self.index = faiss.read_index(str(FAISS_INDEX_FILE))
        
        # load metadata
        with open(META_JSON_FILE, "r", encoding="utf-8") as f:
            self.docs = json.load(f)
        
        
        # reranker initialization
        self.reranker_tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL_NAME)
        self.reranker_model = AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL_NAME)
        
        # gemini initialization
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def query(self, question: str, top_k: int = 25):
        #encode question and select top k chunks using faiss index
        query_vector = self.embedder.encode([question]).astype('float32')
        distances, indices = self.index.search(query_vector, top_k)
        
        retrieved_data = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.docs):
                chunk = self.docs[idx]
                distance = distances[0][i]
                retrieved_data.append({
                    "chunk": chunk,
                    "distance": distance,
                    "text": chunk["text"]
                })
        
        return retrieved_data

    def rerank_and_filter(self, question: str, retrieved_data: List[Dict[str, Any]]):
        #use reranking on top k chunks
        
        if not retrieved_data:
            return []

        # prepare sentence pair for Cross-Encoder
        sentence_pairs = [[question, item['text']] for item in retrieved_data]
        
        # tokenization + run reranker
        features = self.reranker_tokenizer(sentence_pairs, padding=True, truncation=True, return_tensors='pt')
        
        with torch.no_grad():
            scores = self.reranker_model(**features).logits
            
            
            if scores.dim() > 1 and scores.size(dim=1) > 1:
                # binary case - col 1 positive 
                scores = torch.softmax(scores, dim=1)[:, 1].cpu().numpy()
            else:
                # unidimensional case 
                scores = torch.sigmoid(scores).flatten().cpu().numpy()
            

        # sort
        scored_chunks = []
        for i, item in enumerate(retrieved_data):
            scored_chunks.append({
                "chunk": item["chunk"],
                "embedding_distance": item["distance"], # faiss distance
                "reranker_score": scores[i] # relevance score (0 to 1)
            })

        # descending sorting
        scored_chunks.sort(key=lambda x: x['reranker_score'], reverse=True)
        
        return scored_chunks[:RERANKER_TOP_K]


    def answer(self, question: str, top_k_initial: int = 25):
        
        
        # initial retrieval 
        retrieved_data = self.query(question, top_k=top_k_initial)

        # reranking
        final_scored_chunks = self.rerank_and_filter(question, retrieved_data)
        
       
        if not final_scored_chunks:
            return "Nu s-a putut găsi un context relevant după filtrarea Reranker."

        # take context
        context = "\n---\n".join([c["chunk"]["text"] for c in final_scored_chunks])
        
        # source mapping
        source_names = {item["chunk"]["source"] for item in final_scored_chunks}
        source_mapping_lines = []
        
        author_mapping = {
            "creanga_amintiri.txt": "Ion Creangă",
            "creanga_harap_alb.txt": "Ion Creangă",
            "caragiale_scrisoare.txt": "I.L. Caragiale"
        }
        
        for name in source_names:
            author = author_mapping.get(name, "Autor Necunoscut")
            source_mapping_lines.append(f"- Fișierul {name} este asociat cu autorul: {author}")

        SOURCE_MAPPING = "\n".join(source_mapping_lines)
        
        # generation prompt
        FULL_USER_PROMPT = f"""
        Ești un asistent de cercetare specializat în literatura română. Răspunde la întrebarea utilizatorului STRICT pe baza contextului și a asocierilor de metadate.
        
        Reguli de Generare:
        
        1. Răspunde concis și exclusiv în limba română.
        2. Folosește informațiile din secțiunea 'ASOCIERI METADATE' pentru a răspunde la întrebările de tip "cine a scris".
        3. Dacă informația necesară NU se găsește în context sau nu este în asocieri, răspunde: "Nu am informația necesară în documentație."
        4. Citatul trebuie să fie Sursă: [Nume fișier]

        ASOCIERI METADATE (Deduse din fișiere):
        {SOURCE_MAPPING}
        
        CONTEXT (Fragmente filtrate din cărți):
        ---
        {context}
        ---
        
        Întrebare: {question}
        """
        
        contents = [
            {"role": "user", "parts": [{"text": FULL_USER_PROMPT}]}
        ]

        # llm generation
        try:
            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=GenerateContentConfig(
                    temperature=0.0 
                )
            )
            final_answer = response.text
            
        except Exception as e:
            final_answer = f"Eroare API Gemini: {e}"

        sources_string = "\n".join([f"Sursa: {item['chunk']['source']} (Scor Reranker: {item['reranker_score']:.4f})" for item in final_scored_chunks])

        # Răspunsul final
        return f"""Răspuns:
{final_answer}

--- Surse Citabile (Top {RERANKER_TOP_K} Fragmente Rerankate) ---
{sources_string}"""


def run_interactive_chat(rag_system):
   
    print("\n" + "=" * 50)
    print("SISTEM RAG INTERACTIV ACTIVAT")
    print("Introduceți întrebarea (sau tastați 'exit' pentru a ieși).")
    print("=" * 50)
    
    while True:
        try:
            question = input("\nInterogare (RO): ").strip()
            
            if question.lower() in ['exit', 'quit']:
                print("Închidere sistem RAG. La revedere!")
                break
            
            if not question:
                continue

            print("Se procesează...")
            
            result = rag_system.answer(question)
            print(result)

        except Exception as e:
            print(f"\nEroare neașteptată în timpul interogării: {e}")
            break


if __name__ == "__main__":
    try:
             
        # Inițializează sistemul RAG
        rag = RagRetriever()
        run_interactive_chat(rag)

    except ValueError as e:
        print(f"Eroare fatală de configurare: {e}")
    except FileNotFoundError as e:
        print(f"Eroare de fișier: {e}. Vă rugăm să rulați python -m src.data_processor.")
    except Exception as e:
        print(f"Eroare critică la inițializare (Verificați Rerankerul/Torch): {e}")