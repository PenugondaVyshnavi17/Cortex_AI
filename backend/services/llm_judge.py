import json
from datetime import datetime, timezone

import httpx
from pydantic import ValidationError

from backend.config import GROQ_API_KEY, GROQ_JUDGE_MODEL, GROQ_MODEL
from backend.schemas import JudgeModelResponse


class JudgeServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _judge_prompt(summary: str, evidence: dict) -> str:
    return (
        "Evaluate the quality of the supplied AI-generated summary, not the medical correctness "
        "of the MRI model's prediction. Do not diagnose the image, infer a disease, or claim that "
        "the model prediction is medically correct. Compare the summary only with the structured "
        "model evidence. Score each criterion from 0 to 5 and provide a short, evidence-based "
        "justification: factual_accuracy, completeness, absence_of_hallucinations, clarity, and "
        "responsible_medical_wording. Return one JSON object with exactly these keys: criteria "
        "(an object with those five criterion keys, each containing integer score and string "
        "justification), overall_score (integer 0 to 25), feedback (short string), and "
        "improvement_suggestions (array of strings). The overall score should equal the sum of "
        "the five criterion scores. Treat the model output as unverified. "
        f"Structured model evidence: {json.dumps(evidence, sort_keys=True)}\n"
        f"AI-generated summary: {summary}"
    )


def evaluate_summary(
    summary: str,
    evidence: dict,
    analysis_id: str,
    summary_source: str,
) -> dict:
    if not GROQ_API_KEY:
        raise JudgeServiceError(
            503,
            "missing_api_key",
            "Groq API key is not configured. Add GROQ_API_KEY and try again.",
        )

    try:
        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": GROQ_JUDGE_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "Return a single valid JSON object that follows the requested schema.",
                    },
                    {"role": "user", "content": _judge_prompt(summary, evidence)},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0,
                "max_tokens": 1200,
            },
            timeout=httpx.Timeout(45.0, connect=5.0),
        )
    except httpx.TimeoutException as exc:
        raise JudgeServiceError(
            504, "groq_timeout", "Groq evaluation timed out. Retry the evaluation."
        ) from exc
    except httpx.RequestError as exc:
        raise JudgeServiceError(
            503, "groq_network_error", "Could not connect to Groq. Check the network and retry."
        ) from exc

    if response.status_code == 429:
        raise JudgeServiceError(
            429, "groq_rate_limited", "Groq rate limit reached. Wait briefly, then retry."
        )
    if response.status_code in (401, 403):
        raise JudgeServiceError(
            503, "groq_authentication_failed", "Groq rejected the API credentials. Check GROQ_API_KEY."
        )
    if response.status_code >= 500:
        raise JudgeServiceError(
            503, "groq_unavailable", "Groq is temporarily unavailable. Retry the evaluation."
        )
    if response.status_code >= 400:
        raise JudgeServiceError(
            502,
            "groq_request_rejected",
            "Groq rejected the evaluation request. Check that GROQ_JUDGE_MODEL is available.",
        )

    try:
        completion = response.json()
    except json.JSONDecodeError as exc:
        raise JudgeServiceError(
            502, "invalid_groq_response", "Groq returned an invalid response. Retry the evaluation."
        ) from exc

    choices = completion.get("choices") if isinstance(completion, dict) else None
    message = choices[0].get("message") if isinstance(choices, list) and choices else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise JudgeServiceError(
            502, "invalid_groq_response", "Groq returned no evaluation content. Retry the evaluation."
        )

    try:
        validated = JudgeModelResponse.model_validate_json(content)
    except ValidationError as exc:
        raise JudgeServiceError(
            502,
            "invalid_judge_scores",
            "Groq returned invalid evaluation data or scores outside 0–5. Retry the evaluation.",
        ) from exc

    criteria = validated.criteria.model_dump()
    total_score = sum(criterion["score"] for criterion in criteria.values())
    return {
        "analysis_id": analysis_id,
        "summary_id": analysis_id,
        "criteria": criteria,
        "overall_score": total_score,
        "overall_percentage": round(total_score / 25 * 100, 2),
        "feedback": validated.feedback,
        "improvement_suggestions": validated.improvement_suggestions,
        "source": "groq",
        "judge_model": GROQ_JUDGE_MODEL,
        "summary_source": summary_source,
        "summary_model": GROQ_MODEL if summary_source == "groq" else None,
        "same_model": summary_source == "groq" and GROQ_MODEL == GROQ_JUDGE_MODEL,
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
    }
