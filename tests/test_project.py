from pathlib import Path
import sys
import uuid
import pytest

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.main import app
from backend.services.llm_service import fallback_summary
from ml.dataset import verify_dataset
from ml.preprocessing import preprocess_path


client = TestClient(app)


@pytest.fixture(autouse=True)
def authenticated_test_session():
    email = f"test-{uuid.uuid4().hex}@example.com"
    response = client.post("/api/auth/register", json={
        "name": "Test Reviewer",
        "email": email,
        "password": "test-password-123",
    })
    assert response.status_code == 200


def test_verified_dataset():
    result = verify_dataset(ROOT / "data" / "official_dataset" / "Training")
    assert set(result["classes"]) == {"glioma", "meningioma", "notumor", "pituitary"}
    assert len(result["records"]) == 5521
    assert len(result["bad"]) == 0


def test_preprocessing():
    source = next((ROOT / "data" / "official_dataset" / "Training").rglob("*.jpg"))
    tensor = preprocess_path(str(source))
    assert tuple(tensor.shape) == (1, 3, 224, 224)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_evaluation_frontend_assets_disable_caching():
    page = client.get("/evaluation.html")
    assert page.status_code == 200
    assert "analysis-select" in page.text
    assert "judge-summary" not in page.text
    assert "summary-eval-5" in page.text
    assert "no-store" in page.headers["cache-control"]

    script = client.get("/js/evaluation.js?v=summary-eval-5")
    assert script.status_code == 200
    assert "loadAnalyses" in script.text
    assert "judge-summary" not in script.text
    assert "no-store" in script.headers["cache-control"]


def test_dataset_info_endpoint():
    response = client.get("/api/dataset/info")
    assert response.status_code == 200
    assert response.json()["total_files"] == 5712


def test_missing_model_does_not_fake_prediction():
    from backend.main import model_service
    if model_service.model is None:
        response = client.post("/api/analyze", json={"image_id": "notumor/Tr-no_0010.jpg"})
        assert response.status_code in (503, 404)
    else:
        assert model_service.status()["available"] is True


def test_invalid_image_path_rejected():
    response = client.post("/api/analyze", json={"image_id": "../outside.jpg"})
    assert response.status_code in (400, 404)


def test_fallback_summary_is_cautious():
    result = fallback_summary({
        "image_id": "glioma/test.jpg",
        "prediction": "glioma",
        "score": 0.72,
        "flagged": True,
    })
    assert "test.jpg" not in result["summary"]
    assert "not a confirmed medical diagnosis" in result["summary"]
    assert result["source"] == "offline-template"


def test_llm_judge_validates_criteria_and_calculates_total(monkeypatch):
    import json
    import httpx
    import backend.services.llm_judge as judge

    criteria = {
        "factual_accuracy": {"score": 3, "justification": "Mostly matches the evidence."},
        "completeness": {"score": 4, "justification": "Covers the available output."},
        "absence_of_hallucinations": {"score": 5, "justification": "No unsupported findings."},
        "clarity": {"score": 3, "justification": "Understandable wording."},
        "responsible_medical_wording": {"score": 2, "justification": "Could qualify its limitations."},
    }
    completion = {
        "choices": [{"message": {"content": json.dumps({
            "criteria": criteria,
            "overall_score": 25,
            "feedback": "Quality feedback.",
            "improvement_suggestions": ["State that the output needs review."],
        })}}],
    }
    monkeypatch.setattr(judge, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(judge, "GROQ_MODEL", "summary-model")
    monkeypatch.setattr(judge, "GROQ_JUDGE_MODEL", "judge-model")
    monkeypatch.setattr(judge.httpx, "post", lambda *args, **kwargs: httpx.Response(200, json=completion))

    result = judge.evaluate_summary(
        "The AI model predicts glioma. Specialist review is recommended.",
        {"prediction": "glioma", "model_score": 0.8, "abnormality_flag": True},
        "CTX-TEST1234",
        "groq",
    )
    assert result["overall_score"] == 17
    assert result["overall_percentage"] == 68
    assert result["criteria"]["factual_accuracy"] == criteria["factual_accuracy"]
    assert result["same_model"] is False
    assert result["summary_id"] == "CTX-TEST1234"


def test_llm_judge_rejects_missing_key_and_invalid_scores(monkeypatch):
    import json
    import httpx
    import backend.services.llm_judge as judge

    monkeypatch.setattr(judge, "GROQ_API_KEY", "")
    with pytest.raises(judge.JudgeServiceError) as missing_key:
        judge.evaluate_summary("A summary", {}, "CTX-TEST1234", "offline-template")
    assert missing_key.value.code == "missing_api_key"

    invalid = {
        "criteria": {
            "factual_accuracy": {"score": 6, "justification": "Out of range."},
            "completeness": {"score": 4, "justification": "Valid."},
            "absence_of_hallucinations": {"score": 4, "justification": "Valid."},
            "clarity": {"score": 4, "justification": "Valid."},
            "responsible_medical_wording": {"score": 4, "justification": "Valid."},
        },
        "overall_score": 22,
        "feedback": "Feedback.",
        "improvement_suggestions": [],
    }
    monkeypatch.setattr(judge, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(judge.httpx, "post", lambda *args, **kwargs: httpx.Response(
        200, json={"choices": [{"message": {"content": json.dumps(invalid)}}]}
    ))
    with pytest.raises(judge.JudgeServiceError) as invalid_scores:
        judge.evaluate_summary("A summary", {}, "CTX-TEST1234", "offline-template")
    assert invalid_scores.value.code == "invalid_judge_scores"


def test_summary_evaluation_human_scores_and_comparison_persist(monkeypatch):
    analysis = client.post("/api/reviews", json={
        "image_id": "glioma/Tr-gl_0010.jpg",
        "image_name": "Tr-gl_0010.jpg",
        "prediction": "glioma",
        "score": 0.82,
        "threshold": 0.5,
        "model_version": "ResNet18",
        "summary": "The model predicts glioma. Specialist review is recommended.",
        "summary_version": "offline-template",
        "flagged": True,
        "evidence": {"probabilities": {"glioma": 0.82}, "uncertainty": "low"},
    })
    assert analysis.status_code == 200
    analysis_id = analysis.json()["id"]

    listed = client.get("/api/summary/analyses").json()["items"]
    saved = next(item for item in listed if item["id"] == analysis_id)
    assert saved["image_name"] == "Tr-gl_0010.jpg"
    assert saved["prediction"] == "glioma"
    assert saved["score"] == 0.82
    assert saved["flagged"] is True
    assert saved["evidence"]["probabilities"]["glioma"] == 0.82
    assert saved["human_evaluation"] is None

    update = client.post(f"/api/reviews/{analysis_id}/update", json={
        "summary": "Reviewer-edited text that is not the generated summary.",
        "reviewer_notes": "Preserve the AI text for evaluation.",
    })
    assert update.status_code == 200

    human = client.post("/api/summary/manual-score", json={
        "analysis_id": analysis_id,
        "factual_accuracy": 3,
        "completeness": 4,
        "absence_of_hallucinations": 5,
        "clarity": 3,
        "responsible_medical_wording": 2,
        "comments": "Needs a clearer limitation.",
    })
    assert human.status_code == 200
    assert human.json()["overall_score"] == 17

    criteria = {
        "factual_accuracy": {"score": 4, "justification": "Matches the supplied prediction."},
        "completeness": {"score": 4, "justification": "Includes key context."},
        "absence_of_hallucinations": {"score": 5, "justification": "No unsupported finding."},
        "clarity": {"score": 4, "justification": "Concise and clear."},
        "responsible_medical_wording": {"score": 4, "justification": "Requires human review."},
    }

    def fake_evaluation(summary, evidence, requested_id, summary_source):
        assert summary == "The model predicts glioma. Specialist review is recommended."
        assert evidence["prediction"] == "glioma"
        assert evidence["model_score"] == 0.82
        assert evidence["threshold"] == 0.5
        assert evidence["probabilities"]["glioma"] == 0.82
        assert evidence["abnormality_flag"] is True
        return {
            "analysis_id": requested_id,
            "summary_id": requested_id,
            "criteria": criteria,
            "overall_score": 21,
            "overall_percentage": 84,
            "feedback": "Good summary quality.",
            "improvement_suggestions": ["Mention the model limitation."],
            "source": "groq",
            "judge_model": "judge-model",
            "summary_source": summary_source,
            "summary_model": None,
            "same_model": False,
            "evaluation_timestamp": "2026-12-24T00:00:00+00:00",
        }

    monkeypatch.setattr("backend.main.evaluate_summary", fake_evaluation)
    judged = client.post("/api/summary/evaluate", json={"analysis_id": analysis_id})
    assert judged.status_code == 200
    assert judged.json()["overall_score"] == 21

    saved = next(item for item in client.get("/api/summary/analyses").json()["items"] if item["id"] == analysis_id)
    assert saved["llm_evaluation"]["criteria"]["factual_accuracy"]["score"] == 4
    assert saved["human_evaluation"]["criteria_scores"]["factual_accuracy"] == 3
    assert saved["llm_evaluation"]["overall_percentage"] == 84
    assert saved["human_evaluation"]["overall_score"] == 17
    assert saved["human_evaluation"]["comments"] == "Needs a clearer limitation."


def test_legacy_manual_judge_payload_is_rejected():
    response = client.post("/api/summary/evaluate", json={
        "summary": "The model predicts glioma.",
        "image_id": "glioma/Tr-gl_0010.jpg",
        "prediction": "glioma",
        "score": 99.96,
        "flagged": False,
        "evidence": {},
    })
    assert response.status_code == 422
    assert any(
        error["loc"] == ["body", "analysis_id"]
        for error in response.json()["detail"]
    )


def test_llm_judge_maps_timeout_and_invalid_response(monkeypatch):
    import httpx
    import backend.services.llm_judge as judge

    monkeypatch.setattr(judge, "GROQ_API_KEY", "test-key")

    def timeout_request(*args, **kwargs):
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(judge.httpx, "post", timeout_request)
    with pytest.raises(judge.JudgeServiceError) as timeout:
        judge.evaluate_summary("A summary", {}, "CTX-TEST1234", "offline-template")
    assert timeout.value.status_code == 504
    assert timeout.value.code == "groq_timeout"

    monkeypatch.setattr(judge.httpx, "post", lambda *args, **kwargs: httpx.Response(
        200, json={"choices": [{"message": {"content": "not valid JSON"}}]}
    ))
    with pytest.raises(judge.JudgeServiceError) as malformed:
        judge.evaluate_summary("A summary", {}, "CTX-TEST1234", "offline-template")
    assert malformed.value.status_code == 502
    assert malformed.value.code == "invalid_judge_scores"


def test_judge_rate_limit_is_returned_without_fake_score(monkeypatch):
    import backend.services.llm_judge as judge
    import httpx

    monkeypatch.setattr(judge, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(judge.httpx, "post", lambda *args, **kwargs: httpx.Response(429))
    with pytest.raises(judge.JudgeServiceError) as limited:
        judge.evaluate_summary("A summary", {}, "CTX-TEST1234", "offline-template")
    assert limited.value.status_code == 429
    assert limited.value.code == "groq_rate_limited"


def test_completed_analysis_and_evaluation_access_is_user_scoped():
    analysis = client.post("/api/reviews", json={
        "image_id": "glioma/Tr-gl_0010.jpg",
        "prediction": "glioma",
        "score": 0.8,
        "summary": "Specialist review is recommended.",
    })
    assert analysis.status_code == 200
    analysis_id = analysis.json()["id"]

    unauthenticated = TestClient(app)
    assert unauthenticated.get("/api/summary/analyses").status_code == 401
    assert unauthenticated.post("/api/summary/evaluate", json={"analysis_id": analysis_id}).status_code == 401

    other_user = TestClient(app)
    registration = other_user.post("/api/auth/register", json={
        "name": "Other Reviewer",
        "email": f"other-{uuid.uuid4().hex}@example.com",
        "password": "other-password-123",
    })
    assert registration.status_code == 200
    assert all(item["id"] != analysis_id for item in other_user.get("/api/summary/analyses").json()["items"])
    assert other_user.post("/api/summary/evaluate", json={"analysis_id": analysis_id}).status_code == 404


def test_review_model_score_is_bounded():
    response = client.post("/api/reviews", json={
        "image_id": "glioma/Tr-gl_0010.jpg",
        "prediction": "glioma",
        "score": 1.01,
        "summary": "Generated summary.",
    })
    assert response.status_code == 422


def test_selected_batch_analysis():
    response = client.post("/api/analyze/selected", json={
        "image_ids": ["notumor/Tr-no_0010.jpg", "glioma/Tr-gl_0010.jpg"]
    })
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["items"]) == 2
    assert all("summary" in item and "heatmap_url" in item for item in body["items"])


def test_single_upload_analysis():
    source = next((ROOT / "data" / "official_dataset" / "Training").rglob("*.jpg"))
    with source.open("rb") as stream:
        response = client.post(
            "/api/analyze/upload",
            files={"file": (source.name, stream, "image/jpeg")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["image_id"].startswith("upload:")
    assert body["upload_url"].startswith("/api/uploads/")
    assert body["heatmap_url"].startswith("/api/heatmap/upload/")


def test_human_decision_rejection_and_correction_are_audited():
    review_response = client.post("/api/reviews", json={
        "image_id":"notumor/Tr-no_0010.jpg",
        "prediction":"notumor",
        "score":0.995,
        "threshold":0.5,
        "model_version":"ResNet18",
        "summary":"Test summary",
    })
    assert review_response.status_code == 200
    review_id = review_response.json()["id"]
    decision = client.post(f"/api/reviews/{review_id}/decision", json={
        "decision":"reject",
        "correction":"glioma",
        "rejection_reason":"Incorrect class prediction",
        "reviewer_notes":"Test reviewer note",
    })
    assert decision.status_code == 200
    body = decision.json()
    assert body["human_decision"] == "reject"
    assert body["correction"] == "glioma"


def test_dataset_image_returns_valid_bytes():
    response = client.get("/api/dataset/images/glioma/Tr-gl_0010.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")
    assert len(response.content) > 1000


def test_heatmap_returns_valid_jpeg():
    response = client.get("/api/heatmap/glioma/Tr-gl_0010.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:3] == b"\xff\xd8\xff"


def test_fallback_summary_is_short_and_grounded():
    result = fallback_summary({
        "prediction": "glioma",
        "score": 0.9996,
        "flagged": True,
    })
    assert "glioma/Tr-" not in result["summary"]
    assert "Specialist review is recommended" in result["summary"]
    assert "not a confirmed medical diagnosis" in result["summary"]


def test_private_review_is_isolated_between_users():
    first = TestClient(app)
    second = TestClient(app)
    first.post("/api/auth/register", json={
        "name": "First User",
        "email": f"first-{uuid.uuid4().hex}@example.com",
        "password": "password123",
    })
    second.post("/api/auth/register", json={
        "name": "Second User",
        "email": f"second-{uuid.uuid4().hex}@example.com",
        "password": "password123",
    })
    created = first.post("/api/reviews", json={
        "image_id": "glioma/Tr-gl_0010.jpg",
        "prediction": "glioma",
        "score": 0.99,
        "summary": "Private test summary",
    })
    assert created.status_code == 200
    review_id = created.json()["id"]
    assert review_id not in [item["id"] for item in second.get("/api/reviews").json()["items"]]
    assert second.get(f"/api/reports/{review_id}/pdf").status_code == 404
