import json
from pathlib import Path
from src.rag_query_faiss import RagRetriever 
from difflib import SequenceMatcher
import time

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DATA_FILE = BASE_DIR / "src" / "test_data.json"
OUTPUT_EVAL_FILE = BASE_DIR / "data" / "evaluation_results.json"

MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"

def evaluate_rag_system(rag_system, test_data):
    
    results = []
    
    
    TOP_K_EVAL = 20 
    DISTANCE_THRESHOLD_EVAL = 6.0 
    
    print(f"\n======================\nÎncepe Evaluarea pe {len(test_data)} întrebări...\n======================")

    for i, item in enumerate(test_data):
        if i > 0:
                    print(f"Pauză de 25 secunde pentru a evita depășirea cotei API...")
                    time.sleep(25) 
        
        print(f"[{i+1}/{len(test_data)}] Testare: {item['question']}")
        
       
        raw_output = rag_system.answer(
            item['question'], 
            top_k=TOP_K_EVAL, 
            distance_threshold=DISTANCE_THRESHOLD_EVAL 
        )
        
        # get the answer and souces- context
        answer = raw_output.split("--- Surse Citabile")[0].replace("Răspuns:\n", "").strip()
        sources_string = raw_output.split("--- Surse Citabile")[1] if "--- Surse Citabile" in raw_output else ""
        
        # compute metrics
        
        # check if the found source is correct
        is_source_present = any(file_name in sources_string for file_name in item['context_files'])
        
        # extraction score
        llm_answer_normalized = answer.lower().replace('.', '').replace(',', '').strip()
        ground_truth_normalized = item['ground_truth'].lower().replace('.', '').replace(',', '').strip()
        
        # check if key word are present
        gt_words = set(ground_truth_normalized.split())
        
        # ignore the stop words 
        stop_words_ro = {'a', 'al', 'lui', 'din', 'și', 'este', 'se', 'numește', 'cel', 'doi'}
        gt_keywords = {w for w in gt_words if w not in stop_words_ro and len(w) > 2}
        
        # check how many key words from gt are in the answer
        match_count = sum(1 for keyword in gt_keywords if keyword in llm_answer_normalized)
        
        if len(gt_keywords) > 0:
            extraction_success_score = match_count / len(gt_keywords)
        else:
            extraction_success_score = 0.0
            
        if answer.startswith("Nu am informația"):
             extraction_success_score = 0.0
        
        if answer.startswith("Eroare API Gemini: 429"):
            extraction_success_score = 0.0 
        
        results.append({
            "id": item['id'],
            "question": item['question'],
            "ground_truth": item['ground_truth'],
            "llm_response": answer,
            "metrics": {
                "source_retrieved": is_source_present,
                "extraction_score": round(extraction_success_score, 4), 
            },
            "retrieved_context_log": sources_string
        })
        
    return results

def main():
    try:
        
        rag = RagRetriever()

        with open(TEST_DATA_FILE, "r", encoding="utf-8") as f:
            test_data = json.load(f)
            
       
        evaluation_results = evaluate_rag_system(rag, test_data)

        avg_extraction_score = sum(r['metrics']['extraction_score'] for r in evaluation_results) / len(evaluation_results)

        output_data = {
            "overall_extraction_avg": round(avg_extraction_score, 4),
            "results": evaluation_results
        }
        
        with open(OUTPUT_EVAL_FILE, "w", encoding="utf-8") as out:
            json.dump(output_data, out, indent=4, ensure_ascii=False)
            
        print("\n" + "=" * 50)
        print(f"EVALUARE FINALIZATĂ.")
        print(f"Performanță Medie de Extracție (Fidelitate Simplificată): {output_data['overall_extraction_avg'] * 100:.2f}%")
        print(f"Rezultate detaliate salvate în: {OUTPUT_EVAL_FILE}")
        print("======================")

    except FileNotFoundError as e:
        print(f"Eroare: {e}. Asigurați-vă că {TEST_DATA_FILE} și indexul FAISS există.")
    except Exception as e:
        print(f"Eroare neașteptată în Evaluator: {e}")


if __name__ == "__main__":
    main()