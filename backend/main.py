import json
import sys
import uuid
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import bcrypt
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from backend.config import DATABASE_PATH, DATASET_ROOT, FRONTEND_DIR, RESULTS_DIR, GROQ_JUDGE_MODEL, GROQ_MODEL
from backend.database import Database
from backend.schemas import AnalyzeRequest, BatchAnalyzeRequest, ReviewRequest, SummaryRequest
from backend.services.inference import ModelService
from backend.services.llm_service import generate_summary_cached
from backend.services.report_generator import build_pdf
from backend.services.explainability import generate_gradcam
from backend.services.llm_judge import JudgeServiceError, evaluate_summary
from backend.schemas import JudgeRequest, ManualScoreRequest, HumanDecisionRequest, RegisterRequest, LoginRequest
import cv2
import numpy as np
from PIL import Image as PILImage

app = FastAPI(title="Cortex AI", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = Database(DATABASE_PATH)
model_service = ModelService()
UPLOAD_DIR = ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

SESSION_COOKIE = "cortex_session"
SESSION_DAYS = 7
PROTECTED_PAGES = {
    "/workspace.html",
    "/dashboard.html",
    "/reports.html",
    "/evaluation.html",
    "/audit.html",
}


def current_user(request: Request):
    user = db.get_session_user(request.cookies.get(SESSION_COOKIE))
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


@app.middleware("http")
async def protect_private_routes(request: Request, call_next):
    path = request.url.path
    token = request.cookies.get(SESSION_COOKIE)
    user = db.get_session_user(token)
    public_api = (
        path == "/api/health"
        or path == "/api/model/status"
        or path == "/api/evaluation/metrics"
        or path.startswith("/api/dataset/")
        or path.startswith("/api/auth/")
    )
    public_assets = (
        path == "/"
        or path == "/index.html"
        or path == "/login.html"
        or path == "/about.html"
        or path.startswith("/css/")
        or path.startswith("/js/")
        or path.startswith("/favicon")
    )
    if not user and path.startswith("/api/") and not public_api:
        return JSONResponse(status_code=401, content={"detail": "Authentication required"})
    if not user and path in PROTECTED_PAGES:
        return RedirectResponse(url="/login.html", status_code=303)
    if user and path == "/login.html":
        return RedirectResponse(url="/workspace.html", status_code=303)
    return await call_next(request)


@app.middleware("http")
async def prevent_frontend_asset_caching(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path.lower()
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def safe_dataset_image(image_id: str) -> Path:
    image_id = image_id.replace("\\", "/").lstrip("/")
    candidate = (DATASET_ROOT / image_id).resolve()
    try:
        candidate.relative_to(DATASET_ROOT.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid dataset image path")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return candidate


@app.get("/api/health")
def health():
    return {"status": "ok", "model": model_service.status()}


@app.post("/api/auth/register")
def register(request: RegisterRequest, response: Response):
    email = request.email.strip().lower()
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    if db.get_user_by_email(email):
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    password_hash = bcrypt.hashpw(request.password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    user_id = f"USR-{uuid.uuid4().hex[:12].upper()}"
    db.create_user(user_id, request.name.strip(), email, password_hash)
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    db.create_session(token, user_id, expires.isoformat())
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=SESSION_DAYS * 24 * 60 * 60,
        secure=False,
    )
    return {"authenticated": True, "user": {"id": user_id, "name": request.name.strip(), "email": email}}


@app.post("/api/auth/login")
def login(request: LoginRequest, response: Response):
    email = request.email.strip().lower()
    user = db.get_user_by_email(email)
    if not user or not bcrypt.checkpw(request.password.encode("utf-8"), user["password_hash"].encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    db.create_session(token, user["id"], expires.isoformat())
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=SESSION_DAYS * 24 * 60 * 60,
        secure=False,
    )
    return {"authenticated": True, "user": {"id": user["id"], "name": user["name"], "email": user["email"]}}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        db.delete_session(token)
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"authenticated": False}


@app.get("/api/auth/session")
def auth_session(request: Request):
    user = db.get_session_user(request.cookies.get(SESSION_COOKIE))
    if not user:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": {"id": user["id"], "name": user["name"], "email": user["email"]}}


@app.get("/api/dataset/info")
def dataset_info():
    import hashlib
    classes = {}
    files = []
    for folder in sorted([p for p in DATASET_ROOT.iterdir() if p.is_dir()]):
        images = [p for p in folder.glob("*") if p.is_file()]
        classes[folder.name] = len(images)
        files.extend([p for p in images])
    hashes = set()
    duplicate_count = 0
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            duplicate_count += 1
        hashes.add(digest)
    return {
        "dataset": "Mars Shot X Dataset",
        "source": "https://github.com/Sanvitha174/Mars-Shot-X-Dataset-",
        "task": "4-class brain MRI classification",
        "classes": classes,
        "total_files": len(files),
        "deduplicated_files": len(hashes),
        "duplicate_occurrences": duplicate_count,
        "patient_ids": False,
        "masks": False,
        "existing_split": False,
        "formats": [".jpg"],
    }


@app.get("/api/dataset/images")
def dataset_images(limit: int = 100, offset: int = 0, class_name: str = ""):
    limit = max(1, min(limit, 500))
    offset = max(0, offset)
    result = []
    for folder in sorted([p for p in DATASET_ROOT.iterdir() if p.is_dir()]):
        if class_name and folder.name.lower() != class_name.lower():
            continue
        for path in sorted(folder.glob("*.jpg")):
            rel = path.relative_to(DATASET_ROOT).as_posix()
            result.append({
                "id": rel,
                "name": path.name,
                "class": folder.name,
                "url": f"/api/dataset/images/{rel}",
            })
    return {"items": result[offset:offset+limit], "total": len(result), "limit": limit, "offset": offset}


@app.get("/api/dataset/images/{image_id:path}")
def dataset_image(image_id: str):
    return FileResponse(safe_dataset_image(image_id))


@app.get("/api/model/status")
def model_status():
    return model_service.status()


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    path = safe_dataset_image(request.image_id)
    result = model_service.predict_path(str(path))
    if result is None:
        raise HTTPException(status_code=503, detail="Model checkpoint unavailable")
    return {"image_id": request.image_id, **result}


@app.post("/api/analyze/batch")
def analyze_batch(request: BatchAnalyzeRequest):
    results = []
    for image_id in request.image_ids:
        path = safe_dataset_image(image_id)
        prediction = model_service.predict_path(str(path))
        if prediction is None:
            raise HTTPException(status_code=503, detail="Model checkpoint unavailable")
        results.append({"image_id": image_id, **prediction})
    return {"items": results, "count": len(results)}


@app.get("/api/heatmap/upload/{file_id}")
def uploaded_heatmap(file_id: str, mode: str = "overlay"):
    if model_service.model is None:
        raise HTTPException(status_code=503, detail="Grad-CAM unavailable: trained checkpoint is missing")
    if "/" in file_id or "\\" in file_id:
        raise HTTPException(status_code=400, detail="Invalid upload identifier")
    path = (UPLOAD_DIR / file_id).resolve()
    try:
        path.relative_to(UPLOAD_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload path")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Uploaded image not found")
    image = PILImage.open(path).convert("RGB")
    from ml.preprocessing import image_transform
    tensor = image_transform(False)(image).unsqueeze(0)
    cam = generate_gradcam(model_service.model, model_service.device, tensor, model_service.model.layer4[-1])
    heatmap_image = np.uint8(255 * cam)
    heatmap_image = cv2.applyColorMap(heatmap_image, cv2.COLORMAP_JET)
    original = np.array(image.resize((224, 224)).convert("RGB"))
    rendered = heatmap_image if mode == "heatmap" else cv2.addWeighted(original, 0.55, heatmap_image, 0.45, 0)
    ok, encoded = cv2.imencode(".jpg", rendered[:, :, ::-1])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not generate heatmap")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


def generate_item_summary(image_id: str, prediction: dict):
    evidence = {
        "uncertainty": prediction["uncertainty"],
        "probabilities": prediction["probabilities"],
    }
    result = generate_summary_cached(
        image_id,
        json.dumps({
            "prediction": prediction["predicted_class"],
            "score": prediction["abnormality_score"],
            "flagged": prediction["flagged"],
            **evidence,
        }, sort_keys=True),
    )
    result["summary_id"] = f"SUM-{uuid.uuid4().hex[:8].upper()}"
    return result


@app.post("/api/analyze/selected")
def analyze_selected(request: BatchAnalyzeRequest):
    if model_service.model is None:
        raise HTTPException(status_code=503, detail="Model checkpoint unavailable")
    items = []
    for image_id in request.image_ids:
        path = safe_dataset_image(image_id)
        prediction = model_service.predict_path(str(path))
        if prediction is None:
            raise HTTPException(status_code=503, detail="Model checkpoint unavailable")
        summary = generate_item_summary(image_id, prediction)
        items.append({
            "image_id": image_id,
            **prediction,
            "summary": summary,
            "heatmap_url": f"/api/heatmap/{image_id}",
        })
    return {"items": items, "count": len(items), "flagged_count": sum(x["flagged"] for x in items)}


def validate_and_save_upload(upload: UploadFile) -> tuple[Path, str]:
    filename = Path(upload.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="Unsupported MRI image format")
    file_id = f"{uuid.uuid4().hex}{suffix}"
    destination = (UPLOAD_DIR / file_id).resolve()
    try:
        destination.relative_to(UPLOAD_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload path")
    content = upload.file.read(20 * 1024 * 1024)
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")
    destination.write_bytes(content)
    try:
        with PILImage.open(destination) as image:
            image.verify()
    except Exception:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")
    return destination, file_id


@app.post("/api/analyze/upload")
async def analyze_upload(file: UploadFile = File(...)):
    if model_service.model is None:
        raise HTTPException(status_code=503, detail="Model checkpoint unavailable")
    destination, file_id = validate_and_save_upload(file)
    prediction = model_service.predict_path(str(destination))
    summary = generate_item_summary(f"upload:{file_id}", prediction)
    return {
        "image_id": f"upload:{file_id}",
        "upload_url": f"/api/uploads/{file_id}",
        "heatmap_url": f"/api/heatmap/upload/{file_id}",
        **prediction,
        "summary": summary,
    }


@app.post("/api/analyze/upload/batch")
async def analyze_upload_batch(files: list[UploadFile] = File(...)):
    if model_service.model is None:
        raise HTTPException(status_code=503, detail="Model checkpoint unavailable")
    if len(files) > 100:
        raise HTTPException(status_code=400, detail="Maximum batch size is 100 images")
    items = []
    for upload in files:
        destination, file_id = validate_and_save_upload(upload)
        prediction = model_service.predict_path(str(destination))
        summary = generate_item_summary(f"upload:{file_id}", prediction)
        items.append({
            "image_id": f"upload:{file_id}",
            "upload_url": f"/api/uploads/{file_id}",
            "heatmap_url": f"/api/heatmap/upload/{file_id}",
            **prediction,
            "summary": summary,
        })
    return {"items": items, "count": len(items), "flagged_count": sum(x["flagged"] for x in items)}


@app.get("/api/uploads/{file_id}")
def uploaded_image(file_id: str):
    if "/" in file_id or "\\" in file_id:
        raise HTTPException(status_code=400, detail="Invalid upload identifier")
    path = (UPLOAD_DIR / file_id).resolve()
    try:
        path.relative_to(UPLOAD_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload path")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Uploaded image not found")
    return FileResponse(path)


@app.get("/api/heatmap/{image_id:path}")
def heatmap(image_id: str, mode: str = "overlay"):
    if model_service.model is None:
        raise HTTPException(status_code=503, detail="Grad-CAM unavailable: trained checkpoint is missing")
    path = safe_dataset_image(image_id)
    from ml.preprocessing import image_transform
    image = PILImage.open(path).convert("RGB")
    tensor = image_transform(False)(image).unsqueeze(0)
    cam = generate_gradcam(
        model_service.model,
        model_service.device,
        tensor,
        model_service.model.layer4[-1],
    )
    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    original = np.array(image.resize((224, 224)).convert("RGB"))
    if mode == "heatmap":
        rendered = heatmap
    else:
        rendered = cv2.addWeighted(original, 0.55, heatmap, 0.45, 0)
    ok, encoded = cv2.imencode(".jpg", rendered[:, :, ::-1])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not generate heatmap")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


@app.post("/api/summary/generate")
def generate_summary(request: SummaryRequest):
    evidence = {
        "prediction": request.prediction,
        "score": request.score,
        "flagged": request.flagged,
        **request.evidence,
    }
    result = generate_summary_cached(request.image_id, json.dumps(evidence, sort_keys=True))
    result["summary_id"] = f"SUM-{uuid.uuid4().hex[:8].upper()}"
    return result


@app.post("/api/summary/evaluate")
def evaluate_summary_endpoint(request: JudgeRequest, http_request: Request):
    user = current_user(http_request)
    analysis = db.get_review(request.analysis_id, user["id"])
    if not analysis:
        raise HTTPException(status_code=404, detail={"code": "analysis_not_found", "message": "Completed analysis not found"})
    summary = (analysis.get("generated_summary") or analysis.get("summary") or "").strip()
    if not summary:
        raise HTTPException(status_code=422, detail={"code": "missing_summary", "message": "This analysis has no generated summary to evaluate."})
    try:
        structured_evidence = json.loads(analysis.get("evidence_json") or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail={"code": "invalid_analysis_evidence", "message": "Saved model evidence could not be read."}) from exc
    evidence = {
        **structured_evidence,
        "prediction": analysis["prediction"],
        "model_score": analysis["score"],
        "threshold": analysis["threshold"],
        "abnormality_flag": bool(analysis.get("flagged")),
        "model_version": analysis.get("model_version") or "unavailable",
    }
    try:
        result = evaluate_summary(
            summary,
            evidence,
            analysis["id"],
            analysis.get("summary_version") or "offline-template",
        )
    except JudgeServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    db.save_summary_evaluation({
        "user_id": user["id"],
        "summary_id": analysis["id"],
        "evaluator_type": "llm",
        "factual_accuracy": result["criteria"]["factual_accuracy"]["score"],
        "completeness": result["criteria"]["completeness"]["score"],
        "invented_findings": result["criteria"]["absence_of_hallucinations"]["score"],
        "clarity": result["criteria"]["clarity"]["score"],
        "cautious_wording": result["criteria"]["responsible_medical_wording"]["score"],
        "total_score": result["overall_score"],
        "unsupported_claims": "[]",
        "improvement_suggestions": json.dumps(result["improvement_suggestions"]),
        "raw_result": json.dumps(result),
    })
    return result


@app.post("/api/summary/manual-score")
def save_manual_score(request: ManualScoreRequest, http_request: Request):
    user = current_user(http_request)
    analysis = db.get_review(request.analysis_id, user["id"])
    if not analysis:
        raise HTTPException(status_code=404, detail={"code": "analysis_not_found", "message": "Completed analysis not found"})
    if not (analysis.get("generated_summary") or analysis.get("summary") or "").strip():
        raise HTTPException(status_code=422, detail={"code": "missing_summary", "message": "This analysis has no generated summary to evaluate."})
    total = sum((
        request.factual_accuracy,
        request.completeness,
        request.absence_of_hallucinations,
        request.clarity,
        request.responsible_medical_wording,
    ))
    db.save_summary_evaluation({
        "user_id": user["id"],
        "summary_id": request.analysis_id,
        "evaluator_type": "human",
        "factual_accuracy": request.factual_accuracy,
        "completeness": request.completeness,
        "invented_findings": request.absence_of_hallucinations,
        "clarity": request.clarity,
        "cautious_wording": request.responsible_medical_wording,
        "total_score": total,
        "unsupported_claims": "[]",
        "improvement_suggestions": "[]",
        "reviewer": user["name"],
        "comments": request.comments,
        "raw_result": json.dumps({
            "criteria_scores": {
                "factual_accuracy": request.factual_accuracy,
                "completeness": request.completeness,
                "absence_of_hallucinations": request.absence_of_hallucinations,
                "clarity": request.clarity,
                "responsible_medical_wording": request.responsible_medical_wording,
            },
            "comments": request.comments,
        }),
    })
    return {
        "analysis_id": request.analysis_id,
        "overall_score": total,
        "overall_percentage": round(total / 25 * 100, 2),
        "maximum_score": 25,
    }


def _format_saved_evaluation(row: dict) -> dict:
    if row["evaluator_type"] == "human":
        return {
            "criteria_scores": {
                "factual_accuracy": row["factual_accuracy"],
                "completeness": row["completeness"],
                "absence_of_hallucinations": row["invented_findings"],
                "clarity": row["clarity"],
                "responsible_medical_wording": row["cautious_wording"],
            },
            "overall_score": row["total_score"],
            "overall_percentage": round(row["total_score"] / 25 * 100, 2),
            "comments": row["comments"] or "",
            "evaluation_timestamp": row["created_at"],
        }
    return json.loads(row["raw_result"] or "{}")


@app.get("/api/summary/analyses")
def summary_analyses(request: Request):
    user = current_user(request)
    latest_evaluations = {}
    for row in db.list_summary_evaluations(user["id"]):
        latest_evaluations.setdefault(row["summary_id"], {}).setdefault(
            row["evaluator_type"], _format_saved_evaluation(row)
        )

    items = []
    for review in db.list_reviews(user["id"]):
        summary = (review.get("generated_summary") or review.get("summary") or "").strip()
        if not summary:
            continue
        image_id = review["image_id"]
        if image_id.startswith("upload:"):
            upload_id = image_id[len("upload:"):]
            image_path = (UPLOAD_DIR / upload_id).resolve()
            try:
                image_path.relative_to(UPLOAD_DIR.resolve())
            except ValueError as exc:
                raise HTTPException(status_code=500, detail="Saved upload path is invalid") from exc
            image_url = f"/api/uploads/{quote(upload_id)}" if image_path.is_file() else None
        else:
            safe_dataset_image(image_id)
            image_url = f"/api/dataset/images/{quote(image_id, safe='/')}"
        try:
            evidence = json.loads(review.get("evidence_json") or "{}")
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=500, detail="Saved model evidence could not be read") from exc
        evaluations = latest_evaluations.get(review["id"], {})
        summary_source = review.get("summary_version") or "offline-template"
        items.append({
            "id": review["id"],
            "image_id": image_id,
            "image_name": review.get("image_name") or Path(image_id.split(":", 1)[-1]).name,
            "image_url": image_url,
            "prediction": review["prediction"],
            "score": review["score"],
            "threshold": review["threshold"],
            "flagged": bool(review.get("flagged")),
            "model_version": review.get("model_version") or "unavailable",
            "evidence": evidence,
            "summary": summary,
            "summary_source": summary_source,
            "summary_model": GROQ_MODEL if summary_source == "groq" else None,
            "judge_model": GROQ_JUDGE_MODEL,
            "same_model": summary_source == "groq" and GROQ_MODEL == GROQ_JUDGE_MODEL,
            "llm_evaluation": evaluations.get("llm"),
            "human_evaluation": evaluations.get("human"),
        })
    return {"items": items}


@app.get("/api/summary/evaluations")
def summary_evaluations(request: Request):
    user = current_user(request)
    rows = db.list_summary_evaluations(user["id"])
    comparisons = []
    grouped = {}
    for row in rows:
        grouped.setdefault(row["summary_id"], {})[row["evaluator_type"]] = row
    for summary_id, evaluators in grouped.items():
        if "human" in evaluators and "llm" in evaluators:
            comparisons.append({
                "summary_id": summary_id,
                "human_total": evaluators["human"]["total_score"],
                "llm_total": evaluators["llm"]["total_score"],
                "difference": evaluators["human"]["total_score"] - evaluators["llm"]["total_score"],
            })
    return {"items": rows, "comparisons": comparisons}


@app.post("/api/reviews")
def create_review(request: ReviewRequest, http_request: Request):
    user = current_user(http_request)
    review_id = f"CTX-{uuid.uuid4().hex[:8].upper()}"
    review = request.model_dump()
    review.update({
        "id": review_id,
        "user_id": user["id"],
        "human_modifications": "",
        "approval_status": "draft",
    })
    db.create_review(review)
    return review


@app.get("/api/reviews")
def reviews(request: Request):
    user = current_user(request)
    return {"items": db.list_reviews(user["id"])}

@app.post("/api/reviews/{review_id}/approve")
def approve_review(review_id: str, request: Request):
    user = current_user(request)
    if not db.get_review(review_id, user["id"]):
        raise HTTPException(status_code=404, detail="Review not found")
    db.approve_review(review_id)
    return {"id": review_id, "approval_status": "approved"}

@app.post("/api/reviews/{review_id}/decision")
def record_human_decision(review_id: str, request: HumanDecisionRequest, http_request: Request):
    user = current_user(http_request)
    if not db.get_review(review_id, user["id"]):
        raise HTTPException(status_code=404, detail="Review not found")
    if request.decision in {"accept", "needs_review"} and request.correction:
        raise HTTPException(status_code=400, detail="Correction is only applicable when rejecting")
    if request.decision == "reject" and not request.rejection_reason.strip():
        raise HTTPException(status_code=400, detail="A rejection reason is required")
    if request.correction and request.correction not in {"glioma", "meningioma", "pituitary", "notumor"}:
        raise HTTPException(status_code=400, detail="Correction must be a valid dataset classification")
    db.record_human_decision(
        review_id,
        request.decision,
        request.correction,
        request.rejection_reason,
        request.reviewer_notes,
    )
    return {
        "id": review_id,
        "human_decision": request.decision,
        "correction": request.correction,
        "rejection_reason": request.rejection_reason,
        "reviewer_notes": request.reviewer_notes,
    }


@app.post("/api/reviews/{review_id}/update")
def update_review(review_id: str, request: dict, http_request: Request):
    user = current_user(http_request)
    if not db.get_review(review_id, user["id"]):
        raise HTTPException(status_code=404, detail="Review not found")
    db.update_review(
        review_id,
        str(request.get("summary", "")),
        str(request.get("reviewer_notes", "")),
    )
    return {"id": review_id, "approval_status": "draft", "updated": True}


@app.get("/api/evaluation/metrics")
def evaluation_metrics():
    path = RESULTS_DIR / "metrics.json"
    if not path.exists():
        return {"status": "pending", "message": "Evaluation pending"}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/evaluation/predictions")
def evaluation_predictions():
    path = RESULTS_DIR / "predictions.csv"
    if not path.exists():
        return {"status": "pending", "items": []}
    import pandas as pd
    return {"status": "available", "items": pd.read_csv(path).head(500).to_dict(orient="records")}


@app.get("/api/evaluation/history")
def evaluation_history():
    path = RESULTS_DIR / "training_history.json"
    if not path.exists():
        return {"status": "pending", "items": {}}
    return {"status": "available", "items": json.loads(path.read_text(encoding="utf-8"))}


@app.get("/api/audit")
def audit(request: Request):
    user = current_user(request)
    return {"items": db.list_audit(user["id"])}

@app.get("/api/reports/{review_id}/pdf")
def report_pdf(review_id: str, request: Request):
    user = current_user(request)
    review = db.get_review(review_id, user["id"])
    if not review:
        raise HTTPException(status_code=404, detail="Review not found")
    pdf = build_pdf(review)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{review_id}.pdf"'},
    )


FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
