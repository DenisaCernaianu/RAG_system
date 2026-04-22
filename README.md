# RAG_system

This repository implements a high-performance **Retrieval-Augmented Generation (RAG)** system designed to perform precise Question-Answering over unstructured text. The architecture uses a **two-stage retrieval strategy** (Bi-Encoder + Cross-Encoder) to balance speed and accuracy, integrated with **Google Gemini 2.5 Flash**.

## Key Features
- **Two-Stage Retrieval:** Combines the speed of Vector Search with the precision of Neural Re-ranking.
- **Multilingual Support:** Optimized for Romanian and English text using state-of-the-art sentence embeddings.
- **Cost-Efficient Generation:** Leverages Gemini 2.5 Flash for high-quality, low-latency responses.
- **Local Indexing:** Uses FAISS for efficient similarity search.

## System Architecture

The pipeline follows a sophisticated 4-stage process:

1. **Data Processing:** Raw `.txt` files are cleaned, chunked, and converted into dense vector embeddings.
2. **Stage 1: Semantic Retrieval (Fast):**
   - **Model:** `paraphrase-multilingual-mpnet-base-v2` (Bi-Encoder).
   - **Mechanism:** FAISS Index searches for the top **25** semantically closest chunks.
3. **Stage 2: Contextual Re-ranking (Quality):**
   - **Model:** `ms-marco-MiniLM-L-6-v2` (Cross-Encoder).
   - **Mechanism:** Calculates a precise relevance score for each (Query, Chunk) pair. Only the top **5** most relevant chunks are kept.
4. **Stage 3: Generation:**
   - **Model:** `Google Gemini 2.5 Flash`.
   - **Mechanism:** The LLM synthesizes the final answer using only the verified context, significantly reducing hallucinations.
