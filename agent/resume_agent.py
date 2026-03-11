"""
Main Agent Orchestrator: Resume Analyzer Agent
Implements the full multi-step agentic workflow:
Step 1 - Resume Parsing (Tool 1)
Step 2 - Embedding Generation (Tool 2)
Step 3 - Similarity Calculation (Tool 3)
Step 4 - LLM Analysis
Step 5 - Output Validation & Retry (Tool 4)
"""

import logging
import time
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

from config import config
from tools.resume_parser import ResumeParser
from tools.embedding_generator import EmbeddingGenerator
from tools.similarity_calculator import SimilarityCalculator
from tools.output_validator import OutputValidator
from agent.llm_analyzer import LLMAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    """Final result returned by the Resume Analyzer Agent."""
    success: bool = False
    match_score: int = 0
    alignment_level: str = "Low"
    strong_skills: list = field(default_factory=list)
    missing_skills: list = field(default_factory=list)
    improvement_suggestions: list = field(default_factory=list)
    section_feedback: Dict[str, str] = field(default_factory=dict)
    similarity_breakdown: Dict[str, float] = field(default_factory=dict)
    matched_keywords: list = field(default_factory=list)
    missing_keywords: list = field(default_factory=list)
    processing_time_seconds: float = 0.0
    steps_completed: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    error_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "match_score": self.match_score,
            "alignment_level": self.alignment_level,
            "strong_skills": self.strong_skills,
            "missing_skills": self.missing_skills,
            "improvement_suggestions": self.improvement_suggestions,
            "section_feedback": self.section_feedback,
            "similarity_breakdown": self.similarity_breakdown,
            "matched_keywords": self.matched_keywords,
            "missing_keywords": self.missing_keywords,
            "processing_time_seconds": round(self.processing_time_seconds, 2),
            "steps_completed": self.steps_completed,
            "errors": self.errors,
            "error_message": self.error_message,
        }


class ResumeAnalyzerAgent:
    """
    Multi-Step Resume Analyzer Agent

    Implements a production-grade agentic workflow with:
    - Tool-calling architecture (Parse → Embed → Score → LLM → Validate)
    - Failure handling with graceful degradation
    - Token budgeting to control LLM costs
    - Retry logic for malformed JSON outputs
    """

    def __init__(self):
        self.parser = ResumeParser()
        self.embedder = EmbeddingGenerator(model_name=config.EMBEDDING_MODEL)
        self.calculator = SimilarityCalculator()
        self.validator = OutputValidator()
        self.llm = LLMAnalyzer()
        logger.info("ResumeAnalyzerAgent initialized with all tools.")

    def run(self, pdf_bytes: bytes, job_description: str) -> AgentResult:
        """
        Main agent entry point.

        Args:
            pdf_bytes: Raw bytes of the uploaded PDF resume
            job_description: Job description text

        Returns:
            AgentResult with full analysis
        """
        start_time = time.time()
        result = AgentResult()

        logger.info("=" * 60)
        logger.info("AGENT: Starting resume analysis workflow")
        logger.info("=" * 60)

        # ── VALIDATION ────────────────────────────────────────────
        if not job_description or not job_description.strip():
            result.error_message = "Job description cannot be empty."
            result.errors.append(result.error_message)
            logger.error(result.error_message)
            return result

        if not pdf_bytes:
            result.error_message = "No PDF data provided."
            result.errors.append(result.error_message)
            return result

        # ── STEP 1: RESUME PARSING ────────────────────────────────
        logger.info("STEP 1: Parsing resume PDF...")
        try:
            parsed_resume = self.parser.parse_from_bytes(pdf_bytes)

            if parsed_resume.parsing_errors:
                for err in parsed_resume.parsing_errors:
                    result.errors.append(f"Parser warning: {err}")

            if not parsed_resume.full_text:
                result.error_message = "Could not extract text from PDF. The file may be scanned or corrupted."
                result.errors.append(result.error_message)
                return result

            result.steps_completed.append("resume_parsing")
            logger.info(f"STEP 1 ✓ — Extracted {len(parsed_resume.full_text)} chars")

        except Exception as e:
            result.error_message = f"Resume parsing failed: {str(e)}"
            result.errors.append(result.error_message)
            logger.error(result.error_message)
            return result

        # ── STEP 2: EMBEDDING GENERATION ─────────────────────────
        logger.info("STEP 2: Generating embeddings...")
        try:
            resume_chunks = self.parser.get_text_for_embedding(parsed_resume)
            resume_embeddings = self.embedder.encode_chunks(resume_chunks)
            jd_embedding = self.embedder.encode_job_description(job_description)

            result.steps_completed.append("embedding_generation")
            logger.info(f"STEP 2 ✓ — Embedded {len(resume_embeddings)} sections")

        except Exception as e:
            result.error_message = f"Embedding generation failed: {str(e)}"
            result.errors.append(result.error_message)
            logger.error(result.error_message)
            return result

        # ── STEP 3: SIMILARITY CALCULATION ───────────────────────
        logger.info("STEP 3: Computing similarity scores...")
        try:
            similarity_report = self.calculator.calculate(
                resume_embeddings=resume_embeddings,
                jd_embedding=jd_embedding,
                resume_text=parsed_resume.full_text,
                jd_text=job_description,
            )

            result.similarity_breakdown = {
                "overall": similarity_report.overall_score,
                "skills": similarity_report.skills_score,
                "experience": similarity_report.experience_score,
                "keywords": similarity_report.keyword_score,
                "education": similarity_report.education_score,
                **{f"section_{k}": v for k, v in similarity_report.section_scores.items()},
            }
            result.matched_keywords = similarity_report.matched_keywords
            result.missing_keywords = similarity_report.missing_keywords
            result.alignment_level = similarity_report.alignment_level

            result.steps_completed.append("similarity_calculation")
            logger.info(
                f"STEP 3 ✓ — Overall score: {similarity_report.overall_score:.1f}%, "
                f"Alignment: {similarity_report.alignment_level}"
            )

        except Exception as e:
            result.error_message = f"Similarity calculation failed: {str(e)}"
            result.errors.append(result.error_message)
            logger.error(result.error_message)
            return result

        # ── STEP 4 & 5: LLM ANALYSIS + VALIDATION WITH RETRY ─────
        logger.info("STEP 4: Running LLM analysis with structured output...")
        similarity_dict = {
            "overall_score": similarity_report.overall_score,
            "skills_score": similarity_report.skills_score,
            "experience_score": similarity_report.experience_score,
            "keyword_score": similarity_report.keyword_score,
            "education_score": similarity_report.education_score,
            "strong_skills": similarity_report.strong_skills,
            "missing_skills": similarity_report.missing_skills,
        }

        llm_result = None
        bad_output = None
        validation_error = None

        for attempt in range(config.MAX_RETRY_ATTEMPTS):
            logger.info(f"LLM attempt {attempt + 1}/{config.MAX_RETRY_ATTEMPTS}")

            success, raw_result, api_error = self.llm.analyze(
                resume_text=parsed_resume.full_text,
                jd_text=job_description,
                similarity_report_dict=similarity_dict,
                retry_count=attempt,
                previous_bad_output=bad_output,
                previous_error=validation_error,
            )

            if not success:
                result.errors.append(f"LLM attempt {attempt + 1} failed: {api_error}")
                logger.warning(f"LLM API error on attempt {attempt + 1}: {api_error}")

                # If OpenAI fails, use fallback immediately
                if "api" in api_error.lower() or "key" in api_error.lower():
                    logger.warning("API key/auth error detected — using fallback output")
                    break
                continue

            raw_output = raw_result.get("raw", "")
            is_valid, parsed_data, validation_error = self.validator.validate(raw_output)

            if is_valid:
                llm_result = parsed_data
                result.steps_completed.append("llm_analysis")
                result.steps_completed.append("output_validation")
                logger.info(f"STEP 4 & 5 ✓ — LLM succeeded on attempt {attempt + 1}")
                break
            else:
                bad_output = raw_output
                result.errors.append(f"Validation attempt {attempt + 1} failed: {validation_error}")
                logger.warning(f"Validation failed on attempt {attempt + 1}: {validation_error}")

        # ── FINAL RESULT ASSEMBLY ─────────────────────────────────
        if llm_result:
            result.match_score = int(llm_result.get("match_score", similarity_report.overall_score))
            result.strong_skills = llm_result.get("strong_skills", similarity_report.strong_skills)
            result.missing_skills = llm_result.get("missing_skills", similarity_report.missing_skills)
            result.improvement_suggestions = llm_result.get("improvement_suggestions", [])
            result.section_feedback = llm_result.get("section_feedback", {})
        else:
            # Graceful fallback using similarity-only results
            logger.warning("All LLM attempts failed — using similarity-based fallback.")
            fallback = self.validator.get_fallback_output(
                overall_score=similarity_report.overall_score,
                strong_skills=similarity_report.strong_skills,
                missing_skills=similarity_report.missing_skills,
            )
            result.match_score = fallback["match_score"]
            result.strong_skills = fallback["strong_skills"]
            result.missing_skills = fallback["missing_skills"]
            result.improvement_suggestions = fallback["improvement_suggestions"]
            result.section_feedback = fallback["section_feedback"]
            result.errors.append("LLM analysis unavailable — showing similarity-based results.")

        result.success = True
        result.processing_time_seconds = time.time() - start_time

        logger.info("=" * 60)
        logger.info(
            f"AGENT COMPLETE ✓ | Score: {result.match_score}% | "
            f"Time: {result.processing_time_seconds:.2f}s | "
            f"Steps: {result.steps_completed}"
        )
        logger.info("=" * 60)
        return result
