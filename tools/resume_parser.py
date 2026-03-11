"""
Tool 1: Resume Parser
Extracts and cleans text from PDF resumes.
Identifies key sections: Skills, Experience, Education, Projects.
"""

import re
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ParsedResume:
    """Structured representation of a parsed resume."""
    full_text: str = ""
    skills: str = ""
    experience: str = ""
    education: str = ""
    projects: str = ""
    summary: str = ""
    contact: str = ""
    raw_sections: Dict[str, str] = field(default_factory=dict)
    parsing_errors: List[str] = field(default_factory=list)


class ResumeParser:
    """
    Tool 1: PDF Resume Parser
    Extracts clean text from PDF and identifies resume sections.
    """

    SECTION_PATTERNS = {
        "summary": [
            r"(?i)(professional\s+summary|summary|objective|profile|about\s+me)",
        ],
        "skills": [
            r"(?i)(technical\s+skills|skills|core\s+competencies|competencies|technologies)",
        ],
        "experience": [
            r"(?i)(work\s+experience|experience|employment\s+history|professional\s+experience|career)",
        ],
        "education": [
            r"(?i)(education|academic\s+background|qualifications|degrees)",
        ],
        "projects": [
            r"(?i)(projects|personal\s+projects|key\s+projects|portfolio)",
        ],
        "certifications": [
            r"(?i)(certifications|certificates|licens[ec]s?)",
        ],
    }

    def parse(self, pdf_path: str) -> ParsedResume:
        """
        Main entry point: parse a PDF file into structured resume data.

        Args:
            pdf_path: Absolute path to the PDF file

        Returns:
            ParsedResume with full text and section breakdown
        """
        result = ParsedResume()

        try:
            full_text = self._extract_text_from_pdf(pdf_path)
        except Exception as e:
            error_msg = f"PDF extraction failed: {str(e)}"
            logger.error(error_msg)
            result.parsing_errors.append(error_msg)
            return result

        if not full_text.strip():
            result.parsing_errors.append("PDF appears to be empty or unreadable.")
            return result

        # Clean the extracted text
        cleaned_text = self._clean_text(full_text)
        result.full_text = cleaned_text

        # Extract sections
        sections = self._extract_sections(cleaned_text)
        result.raw_sections = sections

        result.skills = sections.get("skills", "")
        result.experience = sections.get("experience", "")
        result.education = sections.get("education", "")
        result.projects = sections.get("projects", "")
        result.summary = sections.get("summary", "")

        logger.info(f"Resume parsed successfully. Sections found: {list(sections.keys())}")
        return result

    def parse_from_bytes(self, pdf_bytes: bytes) -> ParsedResume:
        """Parse a PDF from bytes (for API upload)."""
        import tempfile
        import os

        result = ParsedResume()
        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(pdf_bytes)
                tmp_path = tmp.name

            return self.parse(tmp_path)

        except Exception as e:
            error_msg = f"Failed to parse PDF bytes: {str(e)}"
            logger.error(error_msg)
            result.parsing_errors.append(error_msg)
            return result
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract raw text from PDF using pdfplumber (primary) with PyPDF2 fallback.
        """
        text = ""

        # Primary: pdfplumber (better layout preservation)
        try:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                pages_text = []
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        pages_text.append(page_text)
                text = "\n".join(pages_text)
                if text.strip():
                    logger.info(f"pdfplumber extracted {len(text)} characters from {len(pdf.pages)} pages")
                    return text
        except ImportError:
            logger.warning("pdfplumber not available, trying PyPDF2")
        except Exception as e:
            logger.warning(f"pdfplumber failed: {e}, trying PyPDF2 fallback")

        # Fallback: PyPDF2
        try:
            import PyPDF2
            with open(pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                pages_text = []
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        pages_text.append(page_text)
                text = "\n".join(pages_text)
                logger.info(f"PyPDF2 extracted {len(text)} characters")
                return text
        except Exception as e:
            raise RuntimeError(f"Both PDF parsers failed: {e}")

    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted PDF text.
        - Remove special characters and formatting artifacts
        - Normalize whitespace
        - Remove page numbers
        """
        # Remove null bytes and control characters (except newlines/tabs)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)

        # Normalize unicode dashes and bullets
        text = text.replace('\u2022', '-').replace('\u2013', '-').replace('\u2014', '-')
        text = text.replace('\u2018', "'").replace('\u2019', "'")
        text = text.replace('\u201c', '"').replace('\u201d', '"')

        # Remove standalone page numbers
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

        # Collapse multiple spaces (but keep newlines)
        text = re.sub(r'[ \t]+', ' ', text)

        # Collapse more than 2 consecutive newlines
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Strip leading/trailing whitespace per line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)

        return text.strip()

    def _extract_sections(self, text: str) -> Dict[str, str]:
        """
        Identify and extract sections from resume text using pattern matching.
        """
        sections = {}
        lines = text.split('\n')

        current_section = "header"
        current_content = []
        section_order = ["header"]

        def is_section_header(line: str) -> Optional[str]:
            """Check if a line is a section header and return its normalized name."""
            stripped = line.strip()
            if len(stripped) < 3 or len(stripped) > 60:
                return None
            # Section headers are often ALL CAPS or Title Case with no sentence punctuation
            for section_name, patterns in self.SECTION_PATTERNS.items():
                for pattern in patterns:
                    if re.match(pattern + r'\s*:?\s*$', stripped):
                        return section_name
            return None

        for line in lines:
            section_name = is_section_header(line)
            if section_name and section_name != current_section:
                # Save previous section
                sections[current_section] = '\n'.join(current_content).strip()
                current_section = section_name
                current_content = []
                section_order.append(section_name)
            else:
                current_content.append(line)

        # Save last section
        if current_content:
            sections[current_section] = '\n'.join(current_content).strip()

        # Remove empty sections
        sections = {k: v for k, v in sections.items() if v.strip()}

        return sections

    def get_text_for_embedding(self, parsed: ParsedResume) -> Dict[str, str]:
        """
        Prepare resume text chunks optimized for embedding generation.
        Returns a dict of section_name -> text for targeted similarity.
        """
        chunks = {}

        if parsed.skills:
            chunks["skills"] = parsed.skills
        if parsed.experience:
            # Truncate very long experience sections to avoid token overflow
            exp_text = parsed.experience
            if len(exp_text) > 3000:
                exp_text = exp_text[:3000] + "..."
            chunks["experience"] = exp_text
        if parsed.education:
            chunks["education"] = parsed.education
        if parsed.projects:
            chunks["projects"] = parsed.projects
        if parsed.summary:
            chunks["summary"] = parsed.summary

        # Full resume (capped for LLM input)
        full_text = parsed.full_text
        if len(full_text) > 4000:
            full_text = full_text[:4000] + "\n[... truncated for token management ...]"
        chunks["full"] = full_text

        return chunks
