"""
Tool 3: Similarity Calculator
Computes cosine similarity between resume section embeddings and job description.
Produces a weighted match score and identifies skill gaps.
"""

import logging
import re
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class SimilarityReport:
    """Detailed similarity analysis between resume and job description."""
    overall_score: float = 0.0          # 0-100
    skills_score: float = 0.0           # 0-100
    experience_score: float = 0.0       # 0-100
    keyword_score: float = 0.0          # 0-100
    education_score: float = 0.0        # 0-100
    section_scores: Dict[str, float] = field(default_factory=dict)
    strong_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    matched_keywords: List[str] = field(default_factory=list)
    missing_keywords: List[str] = field(default_factory=list)
    alignment_level: str = "Low"        # "Low", "Medium", "High", "Excellent"


class SimilarityCalculator:
    """
    Tool 3: Semantic Similarity Calculator

    Weighted scoring formula:
        Match Score = 40% Skills + 30% Experience + 20% Keyword Coverage + 10% Education
    """

    # Weight configuration
    WEIGHTS = {
        "skills": 0.40,
        "experience": 0.30,
        "keywords": 0.20,
        "education": 0.10,
    }

    # Common tech skill keywords to extract from JD
    TECH_KEYWORDS = [
        "python", "java", "javascript", "typescript", "react", "angular", "vue",
        "node.js", "nodejs", "fastapi", "django", "flask", "spring", "kubernetes",
        "docker", "aws", "azure", "gcp", "sql", "postgresql", "mysql", "mongodb",
        "redis", "kafka", "rabbitmq", "tensorflow", "pytorch", "scikit-learn",
        "pandas", "numpy", "machine learning", "deep learning", "nlp", "llm",
        "openai", "langchain", "transformers", "embeddings", "rag", "vector",
        "git", "ci/cd", "github", "rest api", "graphql", "microservices",
        "agile", "scrum", "linux", "bash", "terraform", "ansible",
        "data structures", "algorithms", "system design", "api",
    ]

    def calculate(
        self,
        resume_embeddings: Dict[str, np.ndarray],
        jd_embedding: np.ndarray,
        resume_text: str,
        jd_text: str,
    ) -> SimilarityReport:
        """
        Main method: compute full similarity report.

        Args:
            resume_embeddings: Dict of section_name -> embedding
            jd_embedding: Job description embedding
            resume_text: Full resume text (for keyword matching)
            jd_text: Job description text (for keyword extraction)

        Returns:
            SimilarityReport with scores and skill analysis
        """
        report = SimilarityReport()

        # 1. Compute section-level cosine similarities
        section_scores = self._compute_section_similarities(resume_embeddings, jd_embedding)
        report.section_scores = section_scores

        # 2. Extract weighted scores
        report.skills_score = section_scores.get("skills", section_scores.get("full", 50.0))
        report.experience_score = section_scores.get("experience", section_scores.get("full", 50.0))
        report.education_score = section_scores.get("education", section_scores.get("full", 40.0))

        # 3. Keyword analysis
        jd_keywords = self._extract_keywords(jd_text)
        resume_keywords = self._extract_keywords(resume_text)

        matched = [kw for kw in jd_keywords if kw in resume_keywords]
        missing = [kw for kw in jd_keywords if kw not in resume_keywords]

        report.matched_keywords = matched
        report.missing_keywords = missing

        if jd_keywords:
            report.keyword_score = (len(matched) / len(jd_keywords)) * 100
        else:
            report.keyword_score = 60.0

        # 4. Weighted overall score
        report.overall_score = (
            report.skills_score * self.WEIGHTS["skills"]
            + report.experience_score * self.WEIGHTS["experience"]
            + report.keyword_score * self.WEIGHTS["keywords"]
            + report.education_score * self.WEIGHTS["education"]
        )
        report.overall_score = round(min(100.0, report.overall_score), 1)

        # 5. Skill gap analysis
        report.strong_skills = matched[:15]  # Top matched skills
        report.missing_skills = missing[:15]  # Top missing skills

        # 6. Alignment level classification
        report.alignment_level = self._classify_alignment(report.overall_score)

        logger.info(
            f"Similarity computed: overall={report.overall_score:.1f}%, "
            f"skills={report.skills_score:.1f}%, "
            f"keywords matched={len(matched)}/{len(jd_keywords)}"
        )
        return report

    def _compute_section_similarities(
        self,
        resume_embeddings: Dict[str, np.ndarray],
        jd_embedding: np.ndarray,
    ) -> Dict[str, float]:
        """Compute cosine similarity for each resume section vs the JD."""
        scores = {}
        for section_name, embedding in resume_embeddings.items():
            sim = self._cosine_similarity(embedding, jd_embedding)
            # Convert from [-1, 1] range to [0, 100] score
            score = ((sim + 1) / 2) * 100
            scores[section_name] = round(score, 1)
            logger.debug(f"Section '{section_name}' similarity: {score:.1f}%")
        return scores

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def _extract_keywords(self, text: str) -> List[str]:
        """
        Extract relevant technical keywords from text.
        Uses a curated list of tech terms + bigram matching.
        """
        text_lower = text.lower()
        found = []

        for keyword in self.TECH_KEYWORDS:
            # Use word boundary matching
            pattern = r'\b' + re.escape(keyword) + r'\b'
            if re.search(pattern, text_lower):
                found.append(keyword)

        return found

    @staticmethod
    def _classify_alignment(score: float) -> str:
        """Classify overall alignment into human-readable levels."""
        if score >= 80:
            return "Excellent"
        elif score >= 65:
            return "High"
        elif score >= 50:
            return "Medium"
        else:
            return "Low"
