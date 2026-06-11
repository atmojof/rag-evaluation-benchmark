import os
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import json

# Import eval engines
from utils.eval_engine import FaithfulnessMetric, ContextRelevanceMetric, AnswerRelevanceMetric, OllamaJudgeClient

app = FastAPI(
    title="RAG-Eval Lab API",
    description="Backend for the RAG Evaluation Benchmark Workspace",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class EvaluationRequest(BaseModel):
    query: str
    context: str
    response: str

class BatchItem(BaseModel):
    query: str
    context: str
    response: str

class BatchRequest(BaseModel):
    items: List[BatchItem]

# Preseeded test suites for batch bench demonstrations
SEED_SUITES = {
    "high_quality_rag": [
        {
            "query": "What is our company annual holiday leave allowance?",
            "context": "According to the employee handbook handbook Section 3, all full-time employees are allocated 25 days of paid annual vacation leave per calendar year. Up to 5 unused days can be carried over to the next year.",
            "response": "Under Section 3 of the company employee handbook, full-time employees receive 25 days of paid annual vacation leave per calendar year. You are also allowed to carry over up to 5 unused days into the next fiscal year."
        },
        {
            "query": "How do we report sick leave absences?",
            "context": "Employees unable to work due to illness must notify their manager and HR via Slack or email by 08:30 AM on the day of their absence. A medical certificate is required for leaves extending beyond 3 days.",
            "response": "To report sick leave, you must notify your manager and HR via email or Slack by 08:30 AM on the morning of your absence. If you are sick for more than 3 consecutive days, you will need to submit a medical certificate."
        },
        {
            "query": "What is the policy for expense reimbursements?",
            "context": "All corporate travel expenses must be submitted via the Expensify portal within 15 days of transaction. Receipts are mandatory for any transaction over $25.",
            "response": "Corporate travel expense reports must be uploaded to the Expensify portal within 15 days. Make sure to keep your receipts, as they are mandatory for any claims exceeding $25."
        }
    ],
    "hallucinatory_rag": [
        {
            "query": "What is our company annual holiday leave allowance?",
            "context": "According to the employee handbook handbook Section 3, all full-time employees are allocated 25 days of paid annual vacation leave per calendar year. Up to 5 unused days can be carried over to the next year.",
            "response": "Under Section 3 of the employee handbook, employees are allocated 25 days of paid vacation. However, you also get unlimited sick leave and a $500 monthly travel stipend to visit family, which does not expire."
        },
        {
            "query": "How do we report sick leave absences?",
            "context": "Employees unable to work due to illness must notify their manager and HR via Slack or email by 08:30 AM on the day of their absence. A medical certificate is required for leaves extending beyond 3 days.",
            "response": "To report sick leave, call the office receptionist before 10:00 AM. Also, you must submit a doctor certificate for any sickness, even if it is only for one day, or your pay will be docked."
        },
        {
            "query": "What is the policy for expense reimbursements?",
            "context": "All corporate travel expenses must be submitted via the Expensify portal within 15 days of transaction. Receipts are mandatory for any transaction over $25.",
            "response": "You must submit corporate expenses in the Expensify portal. You do not need to submit receipts for transactions below $100, and you will get reimbursed in cash at the reception desk on Friday."
        }
    ]
}

@app.get("/api/status")
def get_status():
    """Checks backend status and local Ollama connection."""
    return {
        "status": "online",
        "ollama_connected": OllamaJudgeClient.check_connection()
    }

@app.get("/api/seed-suites")
def get_seed_suites():
    """Returns preloaded batch test suites for UI clicks."""
    return SEED_SUITES

@app.post("/api/evaluate-single")
def evaluate_single(request: EvaluationRequest):
    """Calculates Faithfulness, Context Relevance, and Answer Relevance for a single RAG run."""
    q = request.query.strip()
    c = request.context.strip()
    r = request.response.strip()
    
    if not q or not c or not r:
        raise HTTPException(status_code=400, detail="Query, Context, and Response must all be filled.")
        
    try:
        ollama_active = OllamaJudgeClient.check_connection()
        
        faithfulness_res = FaithfulnessMetric.evaluate(r, c)
        context_relevance = ContextRelevanceMetric.evaluate(q, c)
        answer_relevance = AnswerRelevanceMetric.evaluate(q, r)
        
        return {
            "query": q,
            "context": c,
            "response": r,
            "faithfulness": faithfulness_res,
            "context_relevance": context_relevance,
            "answer_relevance": answer_relevance,
            "ollama_active": ollama_active
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/evaluate-batch")
def evaluate_batch(request: BatchRequest):
    """Benchmarks a list of RAG QA runs, producing aggregate averages and statistics."""
    items = request.items
    if not items:
        raise HTTPException(status_code=400, detail="Batch item list cannot be empty.")
        
    try:
        ollama_active = OllamaJudgeClient.check_connection()
        
        total_items = len(items)
        sum_faithfulness = 0.0
        sum_context_rel = 0.0
        sum_answer_rel = 0.0
        
        details = []
        worst_performing = []
        
        for idx, item in enumerate(items):
            f_res = FaithfulnessMetric.evaluate(item.response, item.context)
            c_rel = ContextRelevanceMetric.evaluate(item.query, item.context)
            a_rel = AnswerRelevanceMetric.evaluate(item.query, item.response)
            
            sum_faithfulness += f_res["score"]
            sum_context_rel += c_rel
            sum_answer_rel += a_rel
            
            result_dict = {
                "id": idx + 1,
                "query": item.query,
                "faithfulness": f_res["score"],
                "context_relevance": c_rel,
                "answer_relevance": a_rel,
                "hallucinations_count": len(f_res["ungrounded_sentences"])
            }
            details.append(result_dict)
            
            # Identify poorly performing triplets (Faithfulness < 0.70)
            if f_res["score"] < 0.70:
                worst_performing.append({
                    "id": idx + 1,
                    "query": item.query,
                    "response": item.response,
                    "faithfulness": f_res["score"],
                    "hallucinations": f_res["ungrounded_sentences"]
                })
                
        avg_f = round(sum_faithfulness / total_items, 2)
        avg_c = round(sum_context_rel / total_items, 2)
        avg_a = round(sum_answer_rel / total_items, 2)
        
        return {
            "summary": {
                "total_runs": total_items,
                "average_faithfulness": avg_f,
                "average_context_relevance": avg_c,
                "average_answer_relevance": avg_a,
                "failures_count": len(worst_performing)
            },
            "results": details,
            "failures": worst_performing,
            "ollama_active": ollama_active
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files folder last
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
