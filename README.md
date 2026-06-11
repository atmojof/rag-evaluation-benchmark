# RAG-Eval Lab: Hallucination & Quality Auditor

RAG-Eval Lab is a zero-dependency, local **RAG Evaluation Benchmark** designed to audit and benchmark RAG query-context-response triplets. It measures three core dimensions of QA quality: **Faithfulness (Groundedness)**, **Context Relevance**, and **Answer Relevance**.

It features a full-stack implementation running a **FastAPI** backend and a high-fidelity **Glassmorphic Obsidian** dark mode dashboard.

---

## 🌟 Key Features

1. **Groundedness & Hallucination Audits**:
   - **Faithfulness Metric**: Evaluates sentence-by-sentence keyword overlap against the retrieved context to verify that claims are strictly derived from source texts.
   - **Visual Auditor Panel**: Sentences identified as ungrounded (low word match) are highlighted in glowing red borders with hover tooltips detailing the keyword match warning.
2. **Additional RAG Dimensions**:
   - **Context Relevance**: Measures whether the retrieved chunks are relevant to the user query based on query keyword overlap.
   - **Answer Relevance**: Measures if the generated response actually addresses the query based on query keyword overlap.
3. **Batch Benchmarking Bench**:
   - Ingests batch JSON datasets (lists of query-context-response tuples).
   - Produces aggregate averages and compiles a **Radar Chart** (Chart.js) illustrating the QA quality footprint.
   - Outputs a table of runs. Clicking a row dynamically loads it into the Single Evaluation console for detailed auditing.
   - Summarizes failed runs (faithfulness < 0.70) in a dedicated warning checklist.
4. **Preseeded Demonstration Suites**:
   - **High-Quality RAG**: Mocks correct document-grounded responses.
   - **Hallucinatory RAG**: Mocks a malfunctioning LLM that injects ungrounded, fabricated claims.
5. **Optional Ollama connection**: Interfaces with local **Ollama** models (checks tag lists and queries models like Llama3/Mistral to serve as evaluator judges), automatically falling back to the local keyword/regex parser if Ollama is offline.

---

## 🚀 Getting Started

### 📋 Prerequisites
- Python 3.9+
- PIP

### 🔧 Local Installation
1. Navigate to the project directory:
   ```bash
   cd rag-evaluation-benchmark
   ```

2. Install python packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Spin up the development server:
   ```bash
   python -m uvicorn main:app --reload --port 8000
   ```

4. Launch the interface in your browser:
   [http://localhost:8000](http://localhost:8000)

---

## 🐳 Running with Docker

1. Build the Docker image:
   ```bash
   docker build -t rag-evaluation-benchmark .
   ```

2. Spin up the container:
   ```bash
   docker run -p 8000:8000 rag-evaluation-benchmark
   ```

3. Access the dashboard at `http://localhost:8000`.

---

## 🛣️ API Reference

### `GET /api/status`
Checks backend status and queries local Ollama tags.
* **Response**: `{"status": "online", "ollama_connected": true|false}`

### `GET /api/seed-suites`
Fetches the pre-loaded demonstration test suites (High-Quality and Hallucinatory).

### `POST /api/evaluate-single`
Performs quality metrics on a single Query-Context-Response triplet.
* **Payload**: `{"query": "...", "context": "...", "response": "..."}`
* **Response**:
  - `query`: User query text.
  - `context`: Retrieved text.
  - `response`: Generated text.
  - `faithfulness`: Mapped score (0.0 to 1.0) and ungrounded sentences details array.
  - `context_relevance`: Float score (0.0 to 1.0).
  - `answer_relevance`: Float score (0.0 to 1.0).
  - `ollama_active`: Boolean status indicating if local LLM was used.

### `POST /api/evaluate-batch`
Runs evaluations on a batch list of RAG QA tuples.
* **Payload**: `{"items": [{"query": "...", "context": "...", "response": "..."}, ...]}`

---

## 🛠️ Verification & Testing

Verify that all math evaluations, stopword filters, and batch summaries operate correctly:
```bash
python verify_eval.py
```
This tests scoring logic for absolute groundedness, hallucinated segments, and batch statistics.
