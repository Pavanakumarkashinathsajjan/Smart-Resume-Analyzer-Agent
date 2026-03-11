"""
API Routes for Smart Resume Analyzer Agent
"""

import logging
from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from agent.resume_agent import ResumeAnalyzerAgent
from api.models import AnalysisResponse, HealthResponse
from config import config

logger = logging.getLogger(__name__)
router = APIRouter()

# Singleton agent (loads embedding model once)
_agent: ResumeAnalyzerAgent = None


def get_agent() -> ResumeAnalyzerAgent:
    global _agent
    if _agent is None:
        _agent = ResumeAnalyzerAgent()
    return _agent


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model=config.LLM_MODEL,
    )


@router.post("/analyze", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_resume(
    resume: UploadFile = File(..., description="Resume PDF file"),
    job_description: str = Form(..., description="Job description text"),
):
    """
    Analyze a resume PDF against a job description.

    - **resume**: PDF file of the candidate's resume
    - **job_description**: Full text of the job description

    Returns a structured analysis with match score, skill gaps, and improvement suggestions.
    """
    # Validate file type
    if not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted. Please upload a .pdf resume.",
        )

    # Validate JD
    job_description = job_description.strip()
    if len(job_description) < 50:
        raise HTTPException(
            status_code=400,
            detail="Job description is too short. Please provide a detailed job description (at least 50 characters).",
        )

    # Read PDF bytes
    try:
        pdf_bytes = await resume.read()
        if len(pdf_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        if len(pdf_bytes) > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="PDF file too large. Maximum size is 10MB.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {str(e)}")

    logger.info(
        f"Analysis request received: file={resume.filename}, "
        f"pdf_size={len(pdf_bytes)} bytes, jd_length={len(job_description)} chars"
    )

    # Run agent
    try:
        agent = get_agent()
        result = agent.run(pdf_bytes=pdf_bytes, job_description=job_description)
        return AnalysisResponse(**result.to_dict())

    except Exception as e:
        logger.error(f"Agent execution failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
