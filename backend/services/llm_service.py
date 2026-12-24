import json
import os
from functools import lru_cache

import httpx
from dotenv import load_dotenv

load_dotenv()


def fallback_summary(evidence: dict) -> dict:
    predicted = evidence.get("prediction", "unknown")
    class_name = {
        "glioma": "glioma",
        "meningioma": "meningioma",
        "pituitary": "pituitary",
        "notumor": "no tumor",
    }.get(str(predicted).lower(), str(predicted))
    return {
        "summary": (
            f"The AI model predicts the {class_name} category for this MRI image. "
            "Specialist review is recommended. This prediction is not a confirmed medical diagnosis."
        ),
        "limitations": [
            "The model may be incorrect and the output is not clinically validated.",
            "No lesion location, size or severity is established.",
            "Grad-CAM attention is not a confirmed lesion boundary.",
        ],
        "source": "offline-template",
    }


def _grounded_summary(evidence: dict) -> str:
    predicted = evidence.get("prediction", "unknown")
    class_name = {
        "glioma": "glioma",
        "meningioma": "meningioma",
        "pituitary": "pituitary",
        "notumor": "no tumor",
    }.get(str(predicted).lower(), str(predicted))
    return (
        f"The AI model predicts the {class_name} category for this MRI image. "
        "Specialist review is recommended. This prediction is not a confirmed medical diagnosis."
    )


@lru_cache(maxsize=128)
def generate_summary_cached(image_id: str, evidence_json: str) -> dict:
    evidence = json.loads(evidence_json)
    evidence["image_id"] = image_id
    api_key = os.getenv("GROQ_API_KEY", "")
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if not api_key:
        return fallback_summary(evidence)
    prompt = (
        "You are a cautious evidence-grounded MRI review assistant. Use only the structured "
        "evidence provided. Never invent findings, tumor size, location or severity, or recommend "
        "treatment. Do not mention raw image paths or internal identifiers. Write one or two short "
        "plain-language sentences. Clearly require qualified human review and state that this is "
        "not a confirmed diagnosis. "
        "Return JSON with keys summary and limitations. "
        f"Evidence: {json.dumps(evidence)}"
    )
    try:
        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": groq_model,
                "messages": [
                    {"role": "system", "content": "Output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
            },
            timeout=25,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        limitations = parsed.get("limitations", [])
        if isinstance(limitations, str):
            limitations = [limitations]
        if not isinstance(limitations, list):
            limitations = [str(limitations)]
        candidate = str(parsed.get("summary", "")).strip()
        image_id = str(evidence.get("image_id", ""))
        forbidden = (
            not candidate
            or (image_id and image_id in candidate)
            or "specialist review" not in candidate.lower()
            or "not" not in candidate.lower()
            or any(marker in candidate.lower() for marker in (
                "confirmed tumor",
                "confirmed diagnosis",
                "definitively",
                "very high confidence",
                "high confidence",
                "certainty",
            ))
        )
        summary = _grounded_summary(evidence) if forbidden else candidate
        return {"summary": summary, "limitations": limitations, "source": "groq"}
    except Exception:
        return fallback_summary(evidence)
