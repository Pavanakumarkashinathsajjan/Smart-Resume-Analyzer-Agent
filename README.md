# Smart Resume Analyzer Agent

An AI-powered, multi-step Resume Analysis Agent that evaluates resumes against job descriptions using **semantic embeddings**, **cosine similarity**, and **LLM-based reasoning** to produce structured, actionable feedback.

---

## 🏗 Architecture

```
User Upload (PDF + JD)
        ↓
  Tool 1: Resume Parser     → Extracts & cleans text from PDF
        ↓
  Tool 2: Embedding Generator → sentence-transformers vectors
        ↓
  Tool 3: Similarity Calculator → Weighted cosine similarity score
        ↓
  LLM Analyzer (OpenAI)    → Structured JSON feedback (temp=0.2)
        ↓
  Tool 4: Output Validator  → JSON schema validation + retry logic
        ↓
  FastAPI REST API          → Serves results
        ↓
  Premium Dark UI           → Animated gauge, skill badges, suggestions
```

## 🔢 Scoring Formula

| Component       | Weight |
|----------------|--------|
| Skills Similarity | 40% |
| Experience Relevance | 30% |
| Keyword Coverage | 20% |
| Education Relevance | 10% |

---

## 🚀 Quick Start

### 1. Clone / Navigate to Project
```bash
cd "Smart Resume Analyzer Agent"
```

### 2. Create & Activate Virtual Environment
```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

### 5. Run the Server
```bash
python main.py
# OR
uvicorn api.app:app --reload --port 8000
```

### 6. Open the App
Visit: **http://localhost:8000**

API Docs: **http://localhost:8000/docs**

---

## 🧰 Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.10+, FastAPI |
| PDF Parsing | pdfplumber, PyPDF2 |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Similarity | scikit-learn cosine similarity |
| LLM | OpenAI GPT-3.5-turbo / GPT-4 |
| Output Validation | JSON Schema + Pydantic |
| Frontend | HTML5, CSS3, Vanilla JS |

---

## 🧪 Running Tests
```bash
# Activate virtualenv first
source venv/bin/activate
pytest tests/ -v
```

---

## 📊 API Reference

### `POST /api/analyze`
Upload resume PDF and job description for analysis.

**Form Data:**
- `resume` — PDF file (max 10MB)
- `job_description` — Job description text (min 50 chars)

**Response:**
```json
{
  "match_score": 82,
  "alignment_level": "Excellent",
  "strong_skills": ["Python", "FastAPI", "Docker"],
  "missing_skills": ["Kubernetes", "Terraform"],
  "improvement_suggestions": ["..."],
  "section_feedback": {
    "skills": "...",
    "experience": "...",
    "projects": "..."
  },
  "similarity_breakdown": {
    "overall": 82.0,
    "skills": 88.5,
    "experience": 75.2,
    "keywords": 80.0,
    "education": 65.0
  },
  "matched_keywords": ["python", "fastapi", "docker"],
  "missing_keywords": ["kubernetes", "terraform"],
  "processing_time_seconds": 4.2,
  "steps_completed": ["resume_parsing", "embedding_generation", "similarity_calculation", "llm_analysis", "output_validation"]
}
```

### `GET /api/health`
Health check endpoint.

---

## 🛡 Failure Handling

| Failure | Handling |
|---------|---------|
| Invalid PDF | Graceful error with clear message |
| Empty/corrupt PDF | Parsing error returned |
| PDF too large (>10MB) | 400 error before processing |
| LLM returns bad JSON | Retry up to 3 times with repair prompt |
| All LLM retries fail | Similarity-based fallback output |
| Missing JD | Validation before running agent |
| OpenAI API error | Clear error message returned |

---

## 📁 Project Structure

```
Smart Resume Analyzer Agent/
├── main.py                    # Entry point (uvicorn)
├── config.py                  # Centralized config from .env
├── requirements.txt
├── .env.example
│
├── tools/                     # Agent Tools
│   ├── resume_parser.py       # Tool 1: PDF parsing & section extraction
│   ├── embedding_generator.py # Tool 2: sentence-transformers encoding
│   ├── similarity_calculator.py # Tool 3: cosine similarity + scoring
│   └── output_validator.py    # Tool 4: JSON validation + retry
│
├── agent/                     # Agent Orchestration
│   ├── resume_agent.py        # Main orchestrator (5-step pipeline)
│   └── llm_analyzer.py        # OpenAI API + structured prompts
│
├── api/                       # FastAPI REST Layer
│   ├── app.py                 # FastAPI app + CORS + static files
│   ├── routes.py              # /api/analyze, /api/health
│   └── models.py              # Pydantic request/response models
│
├── frontend/                  # Premium Dark UI
│   ├── index.html             # Single-page app
│   ├── styles.css             # Glassmorphism dark design
│   └── app.js                 # Drag-and-drop, gauge animation, results
│
└── tests/
    └── test_agent.py          # Unit tests for all tools
```
