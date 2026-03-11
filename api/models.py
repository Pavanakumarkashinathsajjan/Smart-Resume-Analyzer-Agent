"""
API Models — Pydantic request/response schemas for the FastAPI endpoints.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class AnalysisResponse(BaseModel):
    """Structured response from the Resume Analyzer Agent."""
    success: bool
    match_score: int = Field(ge=0, le=100, description="Overall match score 0-100")
    alignment_level: str = Field(description="Low | Medium | High | Excellent")
    strong_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    improvement_suggestions: List[str] = Field(default_factory=list)
    section_feedback: Dict[str, str] = Field(default_factory=dict)
    similarity_breakdown: Dict[str, float] = Field(default_factory=dict)
    matched_keywords: List[str] = Field(default_factory=list)
    missing_keywords: List[str] = Field(default_factory=list)
    processing_time_seconds: float = 0.0
    steps_completed: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    error_message: str = ""


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    model: str
