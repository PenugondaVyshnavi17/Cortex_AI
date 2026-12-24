from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, List


class AnalyzeRequest(BaseModel):
    image_id: str = Field(min_length=1, max_length=300)


class BatchAnalyzeRequest(BaseModel):
    image_ids: List[str] = Field(min_length=1, max_length=100)


class SummaryRequest(BaseModel):
    image_id: str
    prediction: str
    score: float
    flagged: bool
    evidence: dict = Field(default_factory=dict)


class ReviewRequest(BaseModel):
    image_id: str = Field(min_length=1, max_length=300)
    image_name: str = Field(default="", max_length=255)
    prediction: str = Field(min_length=1, max_length=100)
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = 0.5
    model_version: str = "unavailable"
    summary: str = ""
    summary_version: str = "fallback"
    flagged: bool = False
    evidence: dict = Field(default_factory=dict)
    reviewer_notes: str = ""
    accepted: bool = False
    rejected: bool = False
    human_decision: str = "pending"
    correction: str = ""
    rejection_reason: str = ""


class JudgeRequest(BaseModel):
    analysis_id: str = Field(min_length=1, max_length=100)


class ManualScoreRequest(BaseModel):
    analysis_id: str = Field(min_length=1, max_length=100)
    factual_accuracy: int = Field(ge=0, le=5)
    completeness: int = Field(ge=0, le=5)
    absence_of_hallucinations: int = Field(ge=0, le=5)
    clarity: int = Field(ge=0, le=5)
    responsible_medical_wording: int = Field(ge=0, le=5)
    comments: str = Field(default="", max_length=2000)


class CriterionEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=0, le=5)
    justification: str = Field(min_length=1, max_length=500)


class JudgeCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    factual_accuracy: CriterionEvaluation
    completeness: CriterionEvaluation
    absence_of_hallucinations: CriterionEvaluation
    clarity: CriterionEvaluation
    responsible_medical_wording: CriterionEvaluation


class JudgeModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criteria: JudgeCriteria
    overall_score: int = Field(ge=0, le=25)
    feedback: str = Field(min_length=1, max_length=2000)
    improvement_suggestions: List[str] = Field(max_length=10)


class HumanDecisionRequest(BaseModel):
    decision: str = Field(pattern="^(accept|reject|needs_review)$")
    correction: str = Field(default="", max_length=50)
    rejection_reason: str = Field(default="", max_length=2000)
    reviewer_notes: str = Field(default="", max_length=5000)


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)
