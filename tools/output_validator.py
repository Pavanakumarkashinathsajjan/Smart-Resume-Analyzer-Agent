"""
Tool 4: Output Validator
Validates LLM JSON output against required schema.
Implements retry logic for malformed responses.
"""

import json
import logging
from typing import Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = {
    "match_score": (int, float),
    "strong_skills": list,
    "missing_skills": list,
    "improvement_suggestions": list,
    "section_feedback": dict,
}

SECTION_FEEDBACK_FIELDS = ["skills", "experience", "projects"]


class OutputValidator:
    """
    Tool 4: Validates and sanitizes LLM-generated JSON output.
    Enforces strict schema compliance with auto-repair for minor issues.
    """

    def validate(self, raw_output: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """
        Validate and parse LLM output.

        Returns:
            Tuple of (is_valid, parsed_dict, error_message)
        """
        # Step 1: Extract JSON from raw output (LLM sometimes wraps in markdown)
        json_str = self._extract_json(raw_output)
        if not json_str:
            return False, None, "No valid JSON found in LLM response"

        # Step 2: Parse JSON
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            return False, None, f"JSON parse error: {str(e)}"

        # Step 3: Validate required fields
        missing_fields = []
        type_errors = []

        for field, expected_type in REQUIRED_FIELDS.items():
            if field not in data:
                missing_fields.append(field)
            elif not isinstance(data[field], expected_type):
                type_errors.append(
                    f"'{field}' expected {expected_type.__name__}, got {type(data[field]).__name__}"
                )

        if missing_fields:
            return False, None, f"Missing required fields: {missing_fields}"

        if type_errors:
            return False, None, f"Type errors: {type_errors}"

        # Step 4: Validate match_score range
        score = data["match_score"]
        if not (0 <= score <= 100):
            data["match_score"] = max(0, min(100, score))
            logger.warning(f"match_score {score} clamped to valid range [0, 100]")

        # Step 5: Ensure section_feedback has expected fields (auto-repair)
        for sf_field in SECTION_FEEDBACK_FIELDS:
            if sf_field not in data["section_feedback"]:
                data["section_feedback"][sf_field] = "No feedback provided."

        # Step 6: Sanitize list fields
        for list_field in ["strong_skills", "missing_skills", "improvement_suggestions"]:
            data[list_field] = [str(item).strip() for item in data[list_field] if item]

        logger.info(f"Output validated successfully. Match score: {data['match_score']}")
        return True, data, ""

    def _extract_json(self, text: str) -> Optional[str]:
        """
        Extract JSON from LLM output which may contain markdown fences or extra text.
        """
        text = text.strip()

        # Try raw parse first
        if text.startswith("{"):
            return text

        # Try extracting from markdown code block
        import re
        patterns = [
            r"```json\s*([\s\S]+?)\s*```",
            r"```\s*([\s\S]+?)\s*```",
            r"\{[\s\S]+\}",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                candidate = match.group(1) if "```" in pattern else match.group(0)
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    continue

        return None

    def build_repair_prompt(self, original_prompt: str, bad_output: str, error: str) -> str:
        """
        Build a retry prompt instructing LLM to fix its malformed output.
        """
        return (
            f"{original_prompt}\n\n"
            f"IMPORTANT: Your previous response was malformed. Error: {error}\n"
            f"Previous bad response:\n{bad_output[:500]}\n\n"
            "You MUST respond with ONLY valid JSON matching the exact schema. "
            "No markdown, no explanation, just the JSON object."
        )

    def get_fallback_output(self, overall_score: float, strong_skills: list, missing_skills: list) -> Dict[str, Any]:
        """
        Generate a minimal fallback output when all retries are exhausted.
        """
        return {
            "match_score": int(overall_score),
            "strong_skills": strong_skills[:10],
            "missing_skills": missing_skills[:10],
            "improvement_suggestions": [
                "Add more quantifiable achievements to your experience section.",
                "Include missing technical keywords from the job description.",
                "Tailor your skills section to match the job requirements.",
            ],
            "section_feedback": {
                "skills": f"Found {len(strong_skills)} matching skills. Consider adding: {', '.join(missing_skills[:5])}.",
                "experience": "Highlight measurable impact and relevant technologies used.",
                "projects": "Add projects that demonstrate the required skills.",
            },
        }
