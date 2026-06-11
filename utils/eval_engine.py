import re
import httpx
from typing import List, Dict, Any, Optional, Set

# Standard English stopwords to filter out noise in term-overlap calculations
STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "at", "by", "for", 
    "with", "about", "against", "between", "into", "through", "during", "before", "after", 
    "above", "below", "from", "up", "down", "in", "out", "over", "under", "again", "further", 
    "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", 
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", 
    "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now", 
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", 
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", 
    "who", "whom", "this", "that", "these", "those", "am", "be", "been", "being", "have", 
    "has", "had", "having", "do", "does", "did", "doing", "would", "could", "should", "ought"
}

class OllamaJudgeClient:
    OLLAMA_URL = "http://localhost:11434/api/generate"

    @classmethod
    def check_connection(cls) -> bool:
        """Pings local Ollama service to check if active."""
        try:
            response = httpx.get("http://localhost:11434", timeout=1.0)
            return response.status_code == 200
        except Exception:
            return False

    @classmethod
    def judge_statement(cls, statement: str, context: str) -> Optional[bool]:
        """Queries local Ollama to judge if a statement is supported by the context."""
        if not cls.check_connection():
            return None

        prompt = f"""
        Analyze if the STATEMENT is fully supported and grounded by the CONTEXT. Answer only with 'yes' or 'no'. No extra explanation.
        CONTEXT:
        {context}
        STATEMENT:
        {statement}
        SUPPORTED (yes/no):
        """
        
        try:
            tags_resp = httpx.get("http://localhost:11434/api/tags", timeout=1.0)
            model_name = "llama3"
            if tags_resp.status_code == 200:
                models = [m["name"].split(":")[0] for m in tags_resp.json().get("models", [])]
                if models:
                    model_name = models[0]

            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0}
            }
            
            resp = httpx.post(cls.OLLAMA_URL, json=payload, timeout=8.0)
            if resp.status_code == 200:
                ans = resp.json().get("response", "").strip().lower()
                return "yes" in ans
        except Exception:
            pass
        return None


class FaithfulnessMetric:
    @staticmethod
    def tokenize_clean(text: str) -> Set[str]:
        """Cleans, lowercases, and filters out stopwords from text, returning a set of keywords."""
        words = re.findall(r'\b\w{2,}\b', text.lower())
        return {w for w in words if w not in STOPWORDS}

    @classmethod
    def evaluate(cls, response: str, context: str) -> Dict[str, Any]:
        """
        Calculates Faithfulness (Groundedness) by evaluating sentence-level keyword overlap.
        Flags sentences that have low matching rates (no keywords matched in source context) as hallucinations.
        """
        sentences = re.split(r'(?<=[.!?])\s+', response.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return {"score": 0.0, "ungrounded_sentences": []}
            
        context_words = cls.tokenize_clean(context)
        ungrounded = []
        grounded_count = 0
        
        # Check connection status of Ollama judge
        ollama_active = OllamaJudgeClient.check_connection()

        for idx, sent in enumerate(sentences):
            sent_words = cls.tokenize_clean(sent)
            
            # If a sentence is very short, ignore it in strict overlap check
            if len(sent_words) == 0:
                grounded_count += 1
                continue

            # 1. Try Ollama Judge if active
            if ollama_active:
                judge_result = OllamaJudgeClient.judge_statement(sent, context)
                if judge_result is not None:
                    if judge_result:
                        grounded_count += 1
                    else:
                        ungrounded.append({
                            "index": idx + 1,
                            "sentence": sent,
                            "overlap_percentage": 0,
                            "reason": "Ollama Judge flagged sentence as ungrounded (hallucinatory)."
                        })
                    continue

            # 2. Local Keyword Overlap Fallback
            overlap = sent_words.intersection(context_words)
            overlap_pct = (len(overlap) / len(sent_words)) * 100.0 if sent_words else 100.0
            
            # If less than 20% of keywords match in the context, flag as hallucination
            # Adjust threshold: 20% keyword match is very generous to avoid false positives
            if overlap_pct < 20.0:
                ungrounded.append({
                    "index": idx + 1,
                    "sentence": sent,
                    "overlap_percentage": round(overlap_pct, 1),
                    "reason": f"Only {round(overlap_pct, 1)}% of key words ('{', '.join(overlap)}') matched context."
                })
            else:
                grounded_count += 1
                
        score = grounded_count / len(sentences)
        
        return {
            "score": round(score, 2),
            "ungrounded_sentences": ungrounded
        }


class ContextRelevanceMetric:
    @staticmethod
    def tokenize_clean(text: str) -> Set[str]:
        words = re.findall(r'\b\w{2,}\b', text.lower())
        return {w for w in words if w not in STOPWORDS}

    @classmethod
    def evaluate(cls, query: str, context: str) -> float:
        """Evaluates whether retrieved context is relevant to the query based on keyword overlap."""
        query_words = cls.tokenize_clean(query)
        context_words = cls.tokenize_clean(context)
        
        if not query_words:
            return 1.0
            
        overlap = query_words.intersection(context_words)
        score = len(overlap) / len(query_words)
        return round(min(1.0, score), 2)


class AnswerRelevanceMetric:
    @staticmethod
    def tokenize_clean(text: str) -> Set[str]:
        words = re.findall(r'\b\w{2,}\b', text.lower())
        return {w for w in words if w not in STOPWORDS}

    @classmethod
    def evaluate(cls, query: str, response: str) -> float:
        """Evaluates whether generated response answers the user query based on keyword overlap."""
        query_words = cls.tokenize_clean(query)
        response_words = cls.tokenize_clean(response)
        
        if not query_words:
            return 1.0
            
        overlap = query_words.intersection(response_words)
        score = len(overlap) / len(query_words)
        return round(min(1.0, score), 2)
