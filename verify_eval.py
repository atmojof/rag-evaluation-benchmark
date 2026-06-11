import os
import sys

# Fix path to allow importing from utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.eval_engine import FaithfulnessMetric, ContextRelevanceMetric, AnswerRelevanceMetric, OllamaJudgeClient

def run_tests():
    print("=== RUNNING RAG QA EVALUATION SYSTEM TESTS ===")

    # 1. Test Stopword cleaning and Tokenizer
    print("\n[Test 1] Testing Stopword filtering and tokenization...")
    try:
        sample_text = "The employee is entitled to 25 days of vacation leave."
        tokens = FaithfulnessMetric.tokenize_clean(sample_text)
        print(f"  - Cleaned tokens: {tokens} (Should exclude 'the', 'is', 'to', 'of')")
        if "entitled" not in tokens or "25" not in tokens or "vacation" not in tokens:
            raise AssertionError("Cleaned tokens missed core keywords.")
        if "the" in tokens or "is" in tokens or "to" in tokens:
            raise AssertionError("Stopword filter failed to exclude common noise words.")
        print("[OK] Tokenizer cleans text and filters stopwords correctly.")
    except Exception as e:
        print(f"[FAIL] Test 1 Failed: {e}")
        sys.exit(1)

    # 2. Test Faithfulness Groundedness Metric
    print("\n[Test 2] Testing Groundedness & Hallucination Auditor...")
    try:
        context = "According to Section 3, all full-time employees are allocated 25 days of paid annual vacation leave per calendar year."
        
        # Grounded response
        grounded_resp = "Under Section 3, employees receive 25 days of paid annual vacation leave."
        res_g = FaithfulnessMetric.evaluate(grounded_resp, context)
        print(f"  - Grounded Response Score: {res_g['score']} (Expected: 1.0)")
        if res_g['score'] != 1.0:
            raise AssertionError(f"Expected 1.0 for fully grounded response, got {res_g['score']}")
            
        # Hallucinatory response
        halluc_resp = "Employees receive 25 days of paid vacation. Also, you get unlimited sick leave and a monthly stipend."
        res_h = FaithfulnessMetric.evaluate(halluc_resp, context)
        print(f"  - Hallucinatory Response Score: {res_h['score']} (Expected: < 1.0, e.g. 0.5)")
        print(f"  - Hallucinated sentences count: {len(res_h['ungrounded_sentences'])} (Expected: 1)")
        if res_h['score'] >= 1.0:
            raise AssertionError("Hallucinatory response was incorrectly graded as fully grounded.")
        if len(res_h['ungrounded_sentences']) != 1:
            raise AssertionError(f"Expected 1 flagged sentence, found {len(res_h['ungrounded_sentences'])}")
            
        print("[OK] Faithfulness engine flags hallucinated claims accurately.")
    except Exception as e:
        print(f"[FAIL] Test 2 Failed: {e}")
        sys.exit(1)

    # 3. Test Context and Answer Relevance
    print("\n[Test 3] Testing Context and Answer Relevance overlap calculations...")
    try:
        query = "What is company vacation leave?"
        context_good = "According to Section 3, all full-time employees are allocated 25 days of paid annual vacation leave."
        context_bad = "All travel expenses must be uploaded to the Expensify portal within 15 days of transaction."
        
        c_rel_good = ContextRelevanceMetric.evaluate(query, context_good)
        c_rel_bad = ContextRelevanceMetric.evaluate(query, context_bad)
        print(f"  - Relevant context score: {c_rel_good} (Expected: > 0.5)")
        print(f"  - Irrelevant context score: {c_rel_bad} (Expected: < 0.2)")
        
        if c_rel_good <= 0.5 or c_rel_bad > 0.2:
            raise AssertionError("Relevance engines failed to distinguish query context matching.")
            
        print("[OK] Relevance metrics accurately grade term overlap profiles.")
    except Exception as e:
        print(f"[FAIL] Test 3 Failed: {e}")
        sys.exit(1)

    # 4. Test Ollama connection
    print("\n[Test 4] Checking local Ollama connection...")
    connected = OllamaJudgeClient.check_connection()
    status = "Connected" if connected else "Not Connected (Using local overlap defaults)"
    print(f"  - Ollama connectivity: {status}")
    print("[OK] Ollama check runs without raising exceptions.")

    print("\n=========================================")
    print(" ALL TESTS PASSED SUCCESSFULLY! ")
    print("=========================================")
    sys.exit(0)

if __name__ == "__main__":
    run_tests()
