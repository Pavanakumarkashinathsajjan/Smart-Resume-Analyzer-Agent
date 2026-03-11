"""
Tests for Smart Resume Analyzer Agent
Covers: resume parser, similarity calculator, output validator, and agent pipeline.
"""

import pytest
import json
import numpy as np
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestResumeParser:
    """Tests for the PDF Resume Parser tool."""

    def setup_method(self):
        from tools.resume_parser import ResumeParser
        self.parser = ResumeParser()

    def test_clean_text_removes_extra_whitespace(self):
        raw = "Hello   World\n\n\n\nTest"
        cleaned = self.parser._clean_text(raw)
        assert "   " not in cleaned
        assert "\n\n\n" not in cleaned

    def test_clean_text_removes_control_chars(self):
        raw = "Hello\x00World\x08Test"
        cleaned = self.parser._clean_text(raw)
        assert "\x00" not in cleaned
        assert "\x08" not in cleaned

    def test_clean_text_normalizes_bullets(self):
        raw = "\u2022 Python \u2022 Java \u2022 React"
        cleaned = self.parser._clean_text(raw)
        assert "\u2022" not in cleaned
        assert "Python" in cleaned

    def test_extract_sections_detects_skills(self):
        text = "John Doe\njohn@email.com\n\nSkills\nPython, Java, Docker\n\nExperience\nSoftware Engineer at Google"
        sections = self.parser._extract_sections(text)
        assert "skills" in sections
        assert "Python" in sections["skills"]

    def test_extract_sections_detects_experience(self):
        text = "Name: Jane\n\nWork Experience\n5 years at Amazon\n\nEducation\nBS Computer Science"
        sections = self.parser._extract_sections(text)
        assert "experience" in sections

    def test_get_text_for_embedding_caps_length(self):
        from tools.resume_parser import ParsedResume
        parsed = ParsedResume(
            full_text="x" * 5000,
            experience="y" * 4000,
        )
        chunks = self.parser.get_text_for_embedding(parsed)
        assert len(chunks["full"]) <= 4100  # capped + truncation marker
        assert len(chunks["experience"]) <= 3100

    def test_parse_from_bytes_invalid_pdf_returns_errors(self):
        result = self.parser.parse_from_bytes(b"not a real pdf")
        assert len(result.parsing_errors) > 0


class TestEmbeddingGenerator:
    """Tests for embedding generation."""

    def setup_method(self):
        from tools.embedding_generator import EmbeddingGenerator
        self.embedder = EmbeddingGenerator()

    def test_encode_returns_numpy_array(self):
        embedding = self.embedder.encode("Python developer with 5 years experience")
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape[0] == 384  # all-MiniLM-L6-v2 dimension

    def test_encode_empty_text_returns_zeros(self):
        embedding = self.embedder.encode("")
        assert isinstance(embedding, np.ndarray)
        assert np.all(embedding == 0)

    def test_encode_chunks_returns_dict(self):
        chunks = {
            "skills": "Python, FastAPI, Docker, AWS",
            "experience": "Senior Engineer at Google for 3 years",
        }
        embeddings = self.embedder.encode_chunks(chunks)
        assert "skills" in embeddings
        assert "experience" in embeddings
        assert isinstance(embeddings["skills"], np.ndarray)

    def test_similar_texts_have_higher_similarity(self):
        from tools.similarity_calculator import SimilarityCalculator
        emb1 = self.embedder.encode("Python machine learning engineer")
        emb2 = self.embedder.encode("ML engineer with Python expertise")
        emb3 = self.embedder.encode("Chef preparing Italian cuisine")
        calc = SimilarityCalculator()
        sim_same = calc._cosine_similarity(emb1, emb2)
        sim_diff  = calc._cosine_similarity(emb1, emb3)
        assert sim_same > sim_diff


class TestSimilarityCalculator:
    """Tests for the similarity scoring logic."""

    def setup_method(self):
        from tools.similarity_calculator import SimilarityCalculator
        from tools.embedding_generator import EmbeddingGenerator
        self.calc = SimilarityCalculator()
        self.embedder = EmbeddingGenerator()

    def test_cosine_similarity_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0])
        assert self.calc._cosine_similarity(v, v) == pytest.approx(1.0)

    def test_cosine_similarity_zero_vector(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.zeros(2)
        assert self.calc._cosine_similarity(v1, v2) == 0.0

    def test_classify_alignment(self):
        assert self.calc._classify_alignment(85) == "Excellent"
        assert self.calc._classify_alignment(70) == "High"
        assert self.calc._classify_alignment(55) == "Medium"
        assert self.calc._classify_alignment(40) == "Low"

    def test_keyword_extraction(self):
        text = "We need a Python developer with Docker and AWS experience."
        keywords = self.calc._extract_keywords(text)
        assert "python" in keywords
        assert "docker" in keywords
        assert "aws" in keywords

    def test_keyword_extraction_no_false_positives(self):
        text = "We need a great communicator with leadership skills."
        keywords = self.calc._extract_keywords(text)
        # These general soft skills should not be in our tech keywords list
        assert "leadership" not in keywords

    def test_full_similarity_report(self):
        resume_text = "Python developer. Skills: Python, FastAPI, Docker. 3 years experience."
        jd_text     = "Looking for Python dev with FastAPI, Docker, and AWS."
        resume_emb  = self.embedder.encode_chunks({"full": resume_text, "skills": "Python, FastAPI, Docker"})
        jd_emb      = self.embedder.encode_job_description(jd_text)
        report = self.calc.calculate(resume_emb, jd_emb, resume_text, jd_text)
        assert 0 <= report.overall_score <= 100
        assert isinstance(report.strong_skills, list)
        assert isinstance(report.missing_skills, list)
        assert report.alignment_level in ["Low", "Medium", "High", "Excellent"]


class TestOutputValidator:
    """Tests for the JSON output validator."""

    def setup_method(self):
        from tools.output_validator import OutputValidator
        self.validator = OutputValidator()

    def _valid_json(self):
        return json.dumps({
            "match_score": 82,
            "strong_skills": ["Python", "FastAPI", "Docker"],
            "missing_skills": ["Kubernetes", "Terraform"],
            "improvement_suggestions": [
                "Add more quantifiable achievements.",
                "Include Kubernetes experience.",
            ],
            "section_feedback": {
                "skills": "Strong Python skills noted.",
                "experience": "Add metrics to achievements.",
                "projects": "Mention tech stack per project.",
            }
        })

    def test_valid_json_passes(self):
        is_valid, data, error = self.validator.validate(self._valid_json())
        assert is_valid is True
        assert data is not None
        assert error == ""

    def test_missing_field_fails(self):
        data = {"match_score": 80, "strong_skills": []}
        is_valid, _, error = self.validator.validate(json.dumps(data))
        assert is_valid is False
        assert "missing" in error.lower()

    def test_score_out_of_range_clamped(self):
        raw = self._valid_json()
        parsed = json.loads(raw)
        parsed["match_score"] = 150
        is_valid, data, _ = self.validator.validate(json.dumps(parsed))
        assert is_valid is True
        assert data["match_score"] == 100

    def test_extracts_json_from_markdown_fence(self):
        markdown_json = f"```json\n{self._valid_json()}\n```"
        is_valid, data, _ = self.validator.validate(markdown_json)
        assert is_valid is True

    def test_invalid_json_fails(self):
        is_valid, _, error = self.validator.validate("this is not json at all!!!")
        assert is_valid is False

    def test_fallback_output_is_valid(self):
        fallback = self.validator.get_fallback_output(
            overall_score=55.0,
            strong_skills=["Python", "SQL"],
            missing_skills=["Docker", "AWS"],
        )
        assert "match_score" in fallback
        assert "improvement_suggestions" in fallback
        assert isinstance(fallback["strong_skills"], list)
