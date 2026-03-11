"""
LLM Analyzer
Handles all OpenAI API interactions with low-temperature, structured output enforcement
and token budgeting strategy.
"""

import json
import logging
from typing import Dict, Any, List, Optional, Tuple

from config import config

logger = logging.getLogger(__name__)

ANALYSIS_SYSTEM_PROMPT = """You are an expert technical recruiter and resume coach with deep knowledge of software engineering roles.
Your task is to analyze a candidate's resume against a job description and provide structured, actionable feedback.

You MUST respond with ONLY a valid JSON object — no markdown fences, no explanations, just the JSON.

The JSON must match this exact schema:
{
  "match_score": <integer 0-100>,
  "strong_skills": [<list of strings: skills the candidate has that match the JD>],
  "missing_skills": [<list of strings: important skills from JD that are absent in resume>],
  "improvement_suggestions": [<list of 4-6 specific, actionable improvement suggestions>],
  "section_feedback": {
    "skills": "<string: specific feedback on skills section>",
    "experience": "<string: specific feedback on experience section>",
    "projects": "<string: specific feedback on projects section>"
  }
}

Rules:
- match_score must be a single integer (0-100) reflecting overall alignment
- All lists must contain strings only
- improvement_suggestions must be specific and actionable (not generic)
- Feedback must reference specific job requirements from the JD
- No null values, no empty required fields"""


def build_analysis_prompt(
    resume_text: str,
    jd_text: str,
    similarity_report_dict: Dict[str, Any],
) -> str:
    """
    Build the user message for LLM analysis.
    Applies token budgeting by capping text lengths.
    """
    # Token budgeting — cap inputs to avoid context overflow
    resume_text_capped = resume_text[:3000] if len(resume_text) > 3000 else resume_text
    jd_text_capped = jd_text[:1500] if len(jd_text) > 1500 else jd_text

    strong = ", ".join(similarity_report_dict.get("strong_skills", [])[:10]) or "None identified"
    missing = ", ".join(similarity_report_dict.get("missing_skills", [])[:10]) or "None identified"
    overall_score = similarity_report_dict.get("overall_score", 0)
    keyword_score = similarity_report_dict.get("keyword_score", 0)

    return f"""Analyze the following resume against the job description.

=== JOB DESCRIPTION ===
{jd_text_capped}

=== RESUME ===
{resume_text_capped}

=== SEMANTIC SIMILARITY ANALYSIS ===
Overall Similarity Score: {overall_score:.1f}%
Keyword Match Rate: {keyword_score:.1f}%
Strong/Matched Skills: {strong}
Missing/Gap Skills: {missing}
Skills Section Similarity: {similarity_report_dict.get('skills_score', 0):.1f}%
Experience Section Similarity: {similarity_report_dict.get('experience_score', 0):.1f}%

Based on this analysis, provide your structured JSON evaluation. Ensure match_score accounts for both semantic similarity ({overall_score:.0f}%) and qualitative assessment."""


class LLMAnalyzer:
    """
    LLM Analysis Layer
    Calls OpenAI with structured prompts and low temperature for deterministic output.
    """

    def __init__(self):
        self._client = None

    @property
    def client(self):
        """Lazy-initialize OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=config.OPENAI_API_KEY)
            except ImportError:
                raise ImportError("openai package not installed. Run: pip install openai")
        return self._client

    def analyze(
        self,
        resume_text: str,
        jd_text: str,
        similarity_report_dict: Dict[str, Any],
        retry_count: int = 0,
        previous_bad_output: Optional[str] = None,
        previous_error: Optional[str] = None,
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Call LLM for resume analysis and return structured JSON.

        Returns:
            Tuple of (success, parsed_result, error_message)
        """
        user_message = build_analysis_prompt(resume_text, jd_text, similarity_report_dict)

        # Append repair instructions if this is a retry
        if previous_bad_output and previous_error:
            user_message += (
                f"\n\nPREVIOUS ATTEMPT FAILED: {previous_error}\n"
                f"Bad output was:\n{previous_bad_output[:300]}\n"
                "Please fix the JSON format and respond with ONLY the JSON object."
            )

        try:
            logger.info(
                f"Calling LLM (attempt {retry_count + 1}): model={config.LLM_MODEL}, "
                f"temp={config.LLM_TEMPERATURE}, max_tokens={config.MAX_TOKENS}"
            )
            response = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
                response_format={"type": "json_object"},  # Enforce JSON mode
            )

            raw_output = response.choices[0].message.content
            logger.info(f"LLM response received ({len(raw_output)} chars)")
            return True, {"raw": raw_output}, ""

        except Exception as e:
            error_msg = f"LLM API call failed: {str(e)}"
            logger.error(error_msg)
            return False, {}, error_msg
