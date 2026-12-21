"""
BazarSetu V3.0 - Asynchronous REST API Server for Amar's Flutter Application
Exposes HTTP 202 Accepted upload lifecycle, status polling, SAM 2 refinement, and seller approval.
"""

from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hmac
import json
import logging
import os
import shutil
import threading
import uuid
import weakref
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
import torch
from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from api.schemas import (
    ArtisanListingPayload,
    BatchUploadResponse,
    BppUploadImageResponse,
    DraftApproveRequest,
    DraftBuildRequest,
    DraftEditRequest,
    DraftResponse,
    DuplicateCandidateInfo,
    FidelityInfo,
    HealthResponse,
    JobStatus,
    JobStatusResponse,
    LatencyInfo,
    ListingsListResponse,
    LocalListingSaveResponse,
    ObservabilityEventsResponse,
    PricingCalculateRequest,
    PricingCalculateResponse,
    PublishResponse,
    SellerApprovalRequest,
    SellerApprovalResponse,
    SyncProcessResponse,
    System2AnalyzeRequest,
    System2AnalyzeResponse,
    System2JobState,
    System2StatusResponse,
    System2VerifyQuestionsRequest,
    System2VerifyQuestionsResponse,
    System3VoiceResponse,
    System4FuseResponse,
    System4ResolveRequest,
    System4ResolveResponse,
    TapRefineRequest,
    UploadResponse,
    VisualDuplicateSearchRequest,
    VisualDuplicateSearchResponse,
)
from config import CONFIG
from core.device import DEVICE_MGR
from core.product_master import resolve_within_base, safe_path_segment
from core.store import DurableStore
from pipeline.orchestrator import PipelineExecutionResult, System1Pipeline
from system2.engine import System2Engine
from system2.question_generator import apply_mcq_answers, generate_product_mcqs
from system2.schemas import ProductIntelligenceOutput
from system2.siglip_encoder import SigLIPEncoder
from system2.taxonomy_grounder import TaxonomyGrounder
from system2.visual_search import (
    VisualDuplicateIndex,
    escalate_label_inspection,
    should_escalate_label,
)
from system3 import (
    ASRTimeoutError,
    ASRUpstreamError,
    Gemma4VoiceExtractor,
    System3VoiceEngine,
    UploadedClipInput,
)
from system4 import fuse_product_modalities, resolve_multimodal_record
from system4.schemas import MultimodalProductRecord
from system5.catalogue_builder import (
    CatalogueDraft,
    CatalogueDraftBuilder,
    PublishGateError,
    persist_draft_json,
)
from system6.pricing import calculate_bulk_tiers, calculate_pricing

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BazarSetu.API")

app = FastAPI(
    title="BazarSetu V3.0 - Product Image Intelligence API",
    description="High-throughput, faithful marketplace image processing for Indian artisans and digital commerce.",
    version="3.0.0"
)

# CORS middleware for mobile/web apps (private defaults, no wildcard+credentials)
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost,http://127.0.0.1,http://localhost:3000")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
_allow_creds = "*" not in _allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allow_creds,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Seller-Id", "X-API-Key"],
)

MAX_IMAGE_UPLOAD_BYTES = int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(25 * 1024 * 1024)))
MAX_AUDIO_UPLOAD_BYTES = int(os.getenv("MAX_AUDIO_UPLOAD_BYTES", str(25 * 1024 * 1024)))
DEFAULT_SELLER_ID = "default_artisan"
_PUBLIC_PRODUCT_FOLDERS = {"marketplace", "thumbnails"}

CONFIG.storage_root.mkdir(parents=True, exist_ok=True)


def _check_api_key(x_api_key: Optional[str]) -> None:
    expected = os.getenv("BAZARSETU_API_KEY")
    if expected:
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")


def _resolve_seller_id(
    x_seller_id: Optional[str] = None,
    x_api_key: Optional[str] = None,
) -> str:
    _check_api_key(x_api_key)
    raw = (x_seller_id or "").strip()
    if not raw:
        return DEFAULT_SELLER_ID
    try:
        return safe_path_segment(raw, "X-Seller-Id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _save_upload_limited(upload: UploadFile, dest_path: Path, max_bytes: int) -> int:
    total = 0
    chunk_size = 1024 * 1024
    with open(dest_path, "wb") as out:
        while True:
            chunk = upload.file.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out.close()
                if dest_path.exists():
                    dest_path.unlink()
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
                )
            out.write(chunk)
    return total


def _assert_within_storage_root(raw_path: str, field_name: str = "path") -> Path:
    root_real = os.path.realpath(str(CONFIG.storage_root))
    cand_real = os.path.realpath(raw_path)
    if not cand_real.startswith(root_real + os.sep):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must reside inside the configured storage root.",
        )
    return Path(cand_real)


@app.get("/storage/{subpath:path}", tags=["Media"])
def serve_public_storage_asset(subpath: str):
    """
    Private-by-default static asset route:
    Serves ONLY derived marketplace/thumbnail images inside products/<id>/.
    Blocks original uploads, audio clips, metadata, SQLite DB, and catalog JSON.
    """
    parts = [p for p in subpath.replace("\\", "/").split("/") if p]
    if (
        len(parts) != 4
        or parts[0] != "products"
        or parts[2] not in _PUBLIC_PRODUCT_FOLDERS
    ):
        raise HTTPException(status_code=403, detail="Access to private storage path is forbidden.")
    try:
        safe_pid = safe_path_segment(parts[1], "product_id")
        safe_file = safe_path_segment(parts[3], "filename")
        target = resolve_within_base(CONFIG.storage_root, "products", safe_pid, parts[2], safe_file)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid asset path.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(str(target))


@app.get("/uploads/{subpath:path}", tags=["Media"])
def block_private_uploads(subpath: str):
    """Block unauthenticated public serving of raw uploads."""
    raise HTTPException(status_code=403, detail="Direct access to private uploads is forbidden.")


# In-memory and persisted job state repositories
JOBS_DB: Dict[str, Dict] = {}
SYSTEM2_JOBS_DB: Dict[str, Dict] = {}
CATALOG_DB: Dict[str, Dict] = {}
CATALOG_STORE_FILE = CONFIG.storage_root / "active_listings.json"
pipeline_engine: Optional[System1Pipeline] = None
system2_engine: Optional[System2Engine] = None
siglip_encoder: Optional[SigLIPEncoder] = None
taxonomy_grounder: Optional[TaxonomyGrounder] = None
visual_index: Optional[VisualDuplicateIndex] = None
system3_engine: Optional[System3VoiceEngine] = None
durable_store: Optional[DurableStore] = None
durable_store_path: Optional[Path] = None
executor = ThreadPoolExecutor(max_workers=max(2, DEVICE_MGR.device_count * 2))
system2_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="system2-gpu1")
MAIN_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None
_LOCK_INIT_GUARD = threading.Lock()
_SYSTEM2_GPU1_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()
_BACKGROUND_TASKS: set[asyncio.Task] = set()


def get_durable_store() -> DurableStore:
    global durable_store, durable_store_path
    target = CONFIG.storage_root / "bazarsetu.db"
    if durable_store is None or durable_store_path != target:
        if durable_store is not None:
            try:
                durable_store.close()
            except Exception:
                pass
        durable_store = DurableStore(target)
        durable_store_path = target
    return durable_store


def _get_system2_gpu1_lock() -> asyncio.Lock:
    """Return the single per-event-loop asyncio.Lock serializing GPU 1 llama.cpp calls."""
    loop = asyncio.get_running_loop()
    with _LOCK_INIT_GUARD:
        lock = _SYSTEM2_GPU1_LOCKS.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            _SYSTEM2_GPU1_LOCKS[loop] = lock
        return lock


def get_system2_engine() -> System2Engine:
    global system2_engine
    if system2_engine is None:
        logger.info("Initializing System2Engine (Gemma 4 12B QAT on cuda:1)...")
        system2_engine = System2Engine(lazy_load=True)
    return system2_engine


def get_siglip_encoder() -> SigLIPEncoder:
    global siglip_encoder
    if siglip_encoder is None:
        siglip_encoder = SigLIPEncoder(lazy_load=True)
    return siglip_encoder


def get_taxonomy_grounder() -> TaxonomyGrounder:
    global taxonomy_grounder
    if taxonomy_grounder is None:
        taxonomy_grounder = TaxonomyGrounder(encoder=get_siglip_encoder(), preload_priors=False)
    return taxonomy_grounder


def get_visual_index() -> VisualDuplicateIndex:
    global visual_index
    if visual_index is None:
        visual_index = VisualDuplicateIndex(encoder=get_siglip_encoder())
    return visual_index


def get_system3_engine() -> System3VoiceEngine:
    global system3_engine
    if system3_engine is None:
        extractor = Gemma4VoiceExtractor(system2_engine=system2_engine)
        system3_engine = System3VoiceEngine(
            storage_root=CONFIG.storage_root,
            extractor=extractor,
        )
    elif system2_engine is not None and isinstance(system3_engine.extractor, Gemma4VoiceExtractor):
        system3_engine.extractor.system2_engine = system2_engine
    return system3_engine

def _load_catalog_store():
    global CATALOG_DB
    if CATALOG_STORE_FILE.exists():
        try:
            with open(CATALOG_STORE_FILE, "r", encoding="utf-8") as f:
                CATALOG_DB = json.load(f)
            logger.info(f"Loaded {len(CATALOG_DB)} active listings from {CATALOG_STORE_FILE}")
        except Exception as e:
            logger.warning(f"Could not load catalog store: {e}")

def _save_catalog_store():
    try:
        CATALOG_STORE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CATALOG_STORE_FILE.with_name(f".{CATALOG_STORE_FILE.name}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(CATALOG_DB, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(CATALOG_STORE_FILE)
    except Exception as e:
        logger.warning(f"Could not save catalog store: {e}")

def get_pipeline_engine() -> System1Pipeline:
    global pipeline_engine
    if pipeline_engine is None:
        logger.info("Initializing System1Pipeline engine...")
        pipeline_engine = System1Pipeline()
    return pipeline_engine

@app.on_event("startup")
async def startup_event():
    global MAIN_EVENT_LOOP
    MAIN_EVENT_LOOP = asyncio.get_running_loop()
    get_pipeline_engine()
    _load_catalog_store()
    if os.getenv("SYSTEM2_PRELOAD", "0") == "1":
        get_system2_engine().load()
        get_taxonomy_grounder().precompute_text_priors()
    logger.info("BazarSetu API ready to accept requests.")

def _run_pipeline_job(job_id: str, temp_image_path: Path, product_id: str, force: bool):
    engine = get_pipeline_engine()
    try:
        JOBS_DB[job_id]["status"] = JobStatus.PROCESSING
        logger.info(f"Job {job_id} entering PROCESSING stage...")

        res: PipelineExecutionResult = engine.process_single(
            temp_image_path, product_id=product_id, force=force
        )

        JOBS_DB[job_id]["status"] = JobStatus.VALIDATING
        logger.info(f"Job {job_id} entering VALIDATING stage...")

        # Construct relative URLs for client access
        urls = {}
        if res.original_path:
            p_orig = Path(res.original_path)
            rel_orig = p_orig.relative_to(CONFIG.storage_root)
            urls["original"] = f"/storage/{rel_orig.as_posix()}"

        if res.marketplace_image_path:
            p_market = Path(res.marketplace_image_path)
            rel_market = p_market.relative_to(CONFIG.storage_root)
            urls["marketplace"] = f"/storage/{rel_market.as_posix()}"

        if res.thumbnail_path:
            p_thumb = Path(res.thumbnail_path)
            rel_thumb = p_thumb.relative_to(CONFIG.storage_root)
            urls["thumbnail"] = f"/storage/{rel_thumb.as_posix()}"

        if res.cutout_path:
            p_cutout = Path(res.cutout_path)
            rel_cutout = p_cutout.relative_to(CONFIG.storage_root)
            urls["cutout"] = f"/storage/{rel_cutout.as_posix()}"

        if res.mask_path:
            p_mask = Path(res.mask_path)
            rel_mask = p_mask.relative_to(CONFIG.storage_root)
            urls["mask"] = f"/storage/{rel_mask.as_posix()}"

        final_status = JobStatus.COMPLETED if res.status == "COMPLETED" else JobStatus.ACTION_REQUIRED

        JOBS_DB[job_id].update({
            "asset_id": res.asset_id,
            "status": final_status,
            "seller_message": res.seller_message,
            "quality_code": res.quality_code,
            "completed_at_iso": datetime.now(timezone.utc).isoformat(),
            "urls": urls,
            "bounding_box": list(res.bounding_box),
            "model_name": res.model_name,
            "model_version": res.model_version,
            "fidelity": FidelityInfo(
                delta_e00=res.delta_e00,
                boundary_f1=res.boundary_f1,
                mask_iou=res.mask_iou,
                segmentation_evaluated=res.segmentation_evaluated,
                metric_note=res.metric_note,
                verified=(res.status == "COMPLETED"),
            ),
            "latencies": LatencyInfo(
                gpu_inference_latency_ms=res.gpu_inference_latency_ms,
                total_processing_latency_ms=res.total_latency_ms
            ),
            "metadata_path": res.metadata_path,
            "raw_result": res
        })
        try:
            store = get_durable_store()
            persisted = {k: v for k, v in JOBS_DB[job_id].items() if k != "raw_result"}
            if persisted.get("fidelity") is not None:
                persisted["fidelity"] = persisted["fidelity"].model_dump()
            if persisted.get("latencies") is not None:
                persisted["latencies"] = persisted["latencies"].model_dump()
            if isinstance(persisted.get("status"), JobStatus):
                persisted["status"] = persisted["status"].value
            store.upsert_job(
                job_id=job_id,
                system="system1",
                product_id=product_id,
                status=final_status.value,
                payload=persisted,
                seller_id=JOBS_DB[job_id].get("seller_id", DEFAULT_SELLER_ID),
            )
            store.record_event(
                system="system1",
                model_name=res.model_name,
                model_version=res.model_version,
                status=res.status,
                latency_ms=res.total_latency_ms,
                product_id=product_id,
                detail={"quality_code": res.quality_code, "segmentation_evaluated": res.segmentation_evaluated},
            )
        except Exception as store_exc:
            logger.warning(f"Could not persist job {job_id} to DurableStore: {store_exc}")
        logger.info(f"Job {job_id} finished with status {final_status} in {res.total_latency_ms:.1f} ms.")
        if final_status == JobStatus.COMPLETED:
            _maybe_auto_trigger_system2(
                product_id=product_id,
                front_path=res.marketplace_image_path or res.cutout_path or res.original_path,
            )

    except Exception as e:
        logger.exception(f"Job {job_id} failed: {e}")
        JOBS_DB[job_id]["status"] = JobStatus.FAILED
        JOBS_DB[job_id]["seller_message"] = f"Internal processing error: {e}"
        JOBS_DB[job_id]["completed_at_iso"] = datetime.now(timezone.utc).isoformat()
    finally:
        # Clean up temporary upload
        if temp_image_path.exists():
            temp_image_path.unlink()

@app.get("/", tags=["Health"], status_code=status.HTTP_200_OK)
@app.head("/", tags=["Health"], status_code=status.HTTP_200_OK)
async def root_health(request: Request) -> dict:
    """Root health check matching BPP protocol and uptime pinger expectations."""
    return {
        "status": "ok",
        "service": "BazarSetu Product Image Intelligence BPP",
        "version": "3.0.0",
        "active_listings": len(CATALOG_DB),
        "docs": "/docs",
        "cuda_available": DEVICE_MGR.has_cuda,
        "gpu_count": DEVICE_MGR.device_count,
        "storage_root": str(CONFIG.storage_root)
    }

@app.get("/api/v1/bpp/health", tags=["Artisan App"], status_code=status.HTTP_200_OK)
async def bpp_app_health() -> dict:
    """Quick health check called by Flutter mobile app."""
    return {
        "status": "ok",
        "active_listings": len(CATALOG_DB),
        "gallery_batch_processing": True,
    }

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    devs = [
        f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / (1024**3):.2f} GB)"
        for i in range(torch.cuda.device_count())
    ] if torch.cuda.is_available() else ["CPU"]
    return HealthResponse(
        status="HEALTHY",
        version="3.0.0",
        cuda_available=DEVICE_MGR.has_cuda,
        gpu_count=DEVICE_MGR.device_count,
        devices=devs,
        storage_root=str(CONFIG.storage_root)
    )

@app.post(
    "/v1/products/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Product Image Intelligence"]
)
async def upload_product_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Raw smartphone product photograph (JPEG, PNG, WebP)"),
    product_id: Optional[str] = Form(None, description="Optional custom product identifier"),
    force: bool = Form(False, description="Set True to bypass Quality Gate warnings")
):
    """
    Asynchronous Upload Endpoint:
    Accepts raw smartphone photo and responds with HTTP 202 Accepted in < 300 ms.
    """
    product_id = product_id or f"prod_{uuid.uuid4().hex[:10]}"
    try:
        product_id = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    job_id = f"job_{uuid.uuid4().hex[:12]}"

    # Save uploaded file to temp buffer with streaming size cap
    temp_dir = CONFIG.storage_root / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    temp_file = temp_dir / f"{job_id}{suffix}"

    _save_upload_limited(file, temp_file, MAX_IMAGE_UPLOAD_BYTES)

    # Register job in UPLOADED state
    JOBS_DB[job_id] = {
        "job_id": job_id,
        "product_id": product_id,
        "asset_id": None,
        "status": JobStatus.UPLOADED,
        "seller_message": "Photo uploaded successfully. Processing in progress...",
        "quality_code": "PENDING",
        "created_at_iso": datetime.now(timezone.utc).isoformat(),
        "completed_at_iso": None,
        "urls": None,
        "fidelity": None,
        "latencies": None,
        "seller_approval_status": "PENDING_SELLER_REVIEW"
    }

    # Dispatch to background thread pool
    background_tasks.add_task(_run_pipeline_job, job_id, temp_file, product_id, force)

    return UploadResponse(
        job_id=job_id,
        product_id=product_id,
        status=JobStatus.UPLOADED,
        message="Image received. Processing asynchronously across GPU worker pool.",
        estimated_wait_seconds=2.0
    )

@app.post(
    "/v1/products/upload-batch",
    response_model=BatchUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Product Image Intelligence"]
)
async def upload_product_batch(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(..., description="Batch of 2 to 5 multi-angle photographs (front, side, back, top, detail)"),
    product_id: Optional[str] = Form(None, description="Shared product identifier for multi-angle batch"),
    force: bool = Form(False, description="Set True to bypass Quality Gate warnings")
):
    """
    Multi-Angle Batch Upload Endpoint:
    Accepts 2-5 smartphone product photos and dispatches them across the dual-GPU worker pool.
    """
    if len(files) < 1 or len(files) > 10:
        raise HTTPException(status_code=400, detail="Batch size must be between 1 and 10 photographs (recommended 2-5 angles).")

    product_id = product_id or f"prod_{uuid.uuid4().hex[:10]}"
    try:
        product_id = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    upload_responses: List[UploadResponse] = []

    temp_dir = CONFIG.storage_root / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
        temp_file = temp_dir / f"{job_id}{suffix}"

        _save_upload_limited(file, temp_file, MAX_IMAGE_UPLOAD_BYTES)

        JOBS_DB[job_id] = {
            "job_id": job_id,
            "product_id": product_id,
            "asset_id": None,
            "status": JobStatus.UPLOADED,
            "seller_message": "Photo uploaded successfully. Processing in progress...",
            "quality_code": "PENDING",
            "created_at_iso": datetime.now(timezone.utc).isoformat(),
            "completed_at_iso": None,
            "urls": None,
            "fidelity": None,
            "latencies": None,
            "seller_approval_status": "PENDING_SELLER_REVIEW"
        }

        background_tasks.add_task(_run_pipeline_job, job_id, temp_file, product_id, force)

        upload_responses.append(UploadResponse(
            job_id=job_id,
            product_id=product_id,
            status=JobStatus.UPLOADED,
            message=f"Photo '{file.filename}' queued for GPU processing.",
            estimated_wait_seconds=2.5
        ))

    return BatchUploadResponse(
        batch_id=batch_id,
        product_id=product_id,
        total_images=len(files),
        jobs=upload_responses,
        status=JobStatus.UPLOADED,
        message=f"Accepted batch of {len(files)} photos for product '{product_id}'. Processing across dual-T4 GPUs."
    )

@app.get(
    "/v1/jobs/{job_id}",
    response_model=JobStatusResponse,
    tags=["Product Image Intelligence"]
)
def get_job_status(job_id: str):
    """
    Polling Endpoint for Amar's Flutter App:
    Returns job progress: UPLOADED -> PROCESSING -> VALIDATING -> COMPLETED
    """
    data = JOBS_DB.get(job_id)
    if data is None:
        persisted = get_durable_store().get_job(job_id)
        if persisted is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        data = persisted
        return JobStatusResponse(
            job_id=data["job_id"],
            product_id=data["product_id"],
            asset_id=data.get("asset_id"),
            status=JobStatus(data["status"]),
            seller_message=data["seller_message"],
            quality_code=data["quality_code"],
            created_at_iso=data["created_at_iso"],
            completed_at_iso=data.get("completed_at_iso"),
            urls=data.get("urls"),
            bounding_box=data.get("bounding_box"),
            model_name=data.get("model_name"),
            model_version=data.get("model_version"),
            fidelity=FidelityInfo(**data["fidelity"]) if isinstance(data.get("fidelity"), dict) else data.get("fidelity"),
            latencies=LatencyInfo(**data["latencies"]) if isinstance(data.get("latencies"), dict) else data.get("latencies"),
            seller_approval_status=data.get("seller_approval_status", "PENDING_SELLER_REVIEW"),
        )

    return JobStatusResponse(
        job_id=data["job_id"],
        product_id=data["product_id"],
        asset_id=data.get("asset_id"),
        status=data["status"],
        seller_message=data["seller_message"],
        quality_code=data["quality_code"],
        created_at_iso=data["created_at_iso"],
        completed_at_iso=data.get("completed_at_iso"),
        urls=data.get("urls"),
        bounding_box=data.get("bounding_box"),
        model_name=data.get("model_name"),
        model_version=data.get("model_version"),
        fidelity=data.get("fidelity"),
        latencies=data.get("latencies"),
        seller_approval_status=data.get("seller_approval_status", "PENDING_SELLER_REVIEW")
    )

@app.post(
    "/v1/jobs/{job_id}/refine",
    response_model=JobStatusResponse,
    tags=["Product Image Intelligence"]
)
def refine_segmentation(job_id: str, req: TapRefineRequest):
    """
    Interactive SAM 2 Tap Refinement:
    Accepts normalized (x, y) coordinate tap from seller to refine intricate edges.
    """
    if job_id not in JOBS_DB:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    
    job_data = JOBS_DB[job_id]
    res: PipelineExecutionResult = job_data.get("raw_result")
    if not res or not res.mask_path:
        raise HTTPException(status_code=400, detail="Cannot refine before initial segmentation completes.")

    # Load current mask and stored original
    engine = get_pipeline_engine()
    dirs = engine.master_manager.init_bundle(res.product_id)
    orig_path = dirs["original"] / f"{res.asset_id}_original{Path(res.marketplace_image_path).suffix}"
    
    # Fallback to any file in original if suffix differs
    if not orig_path.exists():
        candidates = list(dirs["original"].glob(f"{res.asset_id}_original*"))
        if candidates:
            orig_path = candidates[0]
        else:
            raise HTTPException(status_code=500, detail="Original raw asset could not be located.")

    img_bgr = cv2.imread(str(orig_path))
    current_mask = cv2.imread(res.mask_path, cv2.IMREAD_GRAYSCALE)

    # Execute SAM 2 Tap Refinement
    refiner = engine.sam2_refiners[0]
    refine_res = refiner.refine_tap(
        image_bgr=img_bgr,
        current_mask=current_mask,
        norm_x=req.norm_x,
        norm_y=req.norm_y,
        is_foreground=req.is_foreground
    )

    # Re-apply Stage F Polish and Stage G Grounded Rendering
    polish_res = engine.stage_f.process(img_bgr, refine_res.refined_mask)
    render_res = engine.stage_g.render(polish_res.polished_cutout)
    fid_res = engine.stage_h.verify(img_bgr, polish_res.polished_bgr, refine_res.refined_mask)

    # Overwrite derived assets in write-protected structure
    cv2.imwrite(res.mask_path, refine_res.refined_mask)
    cv2.imwrite(res.cutout_path, polish_res.polished_cutout)
    cv2.imwrite(res.marketplace_image_path, render_res.marketplace_image, [cv2.IMWRITE_WEBP_QUALITY, 92])
    cv2.imwrite(res.thumbnail_path, render_res.thumbnail_image, [cv2.IMWRITE_WEBP_QUALITY, 85])

    # Update state
    job_data["fidelity"] = FidelityInfo(
        delta_e00=fid_res.delta_e00,
        boundary_f1=fid_res.boundary_f1,
        mask_iou=fid_res.mask_iou,
        segmentation_evaluated=fid_res.segmentation_evaluated,
        metric_note=fid_res.metric_note,
        verified=fid_res.verified,
    )
    job_data["seller_message"] = "Edge refined successfully. Ready for seller review."
    
    return get_job_status(job_id)

@app.post(
    "/v1/products/{product_id}/approve",
    response_model=SellerApprovalResponse,
    tags=["Product Image Intelligence"]
)
def approve_product_listing(
    product_id: str,
    req: SellerApprovalRequest,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """
    Seller Handshake Endpoint ("Sahi Hai"):
    Locks seller approval and persists status in the exact Product Master metadata file.
    """
    seller_id = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
        meta_dir = resolve_within_base(CONFIG.storage_root / "products", safe_pid, "metadata")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not meta_dir.exists():
        raise HTTPException(status_code=404, detail=f"No metadata found for product '{safe_pid}'.")

    if req.asset_id:
        try:
            safe_aid = safe_path_segment(req.asset_id, "asset_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        target_meta = resolve_within_base(meta_dir, f"{safe_aid}_metadata.json")
        if not target_meta.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Metadata for asset_id '{safe_aid}' not found under product '{safe_pid}'.",
            )
    else:
        meta_files = list(meta_dir.glob("*_metadata.json"))
        if not meta_files:
            raise HTTPException(status_code=404, detail=f"No metadata found for product '{safe_pid}'.")
        target_meta = max(meta_files, key=lambda p: p.stat().st_mtime)

    with open(target_meta, "r", encoding="utf-8") as f:
        meta_data = json.load(f)

    status_str = "APPROVED_SAHI_HAI" if req.seller_approved else "REJECTED_BY_SELLER"
    meta_data["seller_approval_status"] = status_str
    meta_data["seller_approval_timestamp"] = datetime.now(timezone.utc).isoformat()
    meta_data["seller_id"] = seller_id
    if req.feedback_note:
        meta_data["seller_feedback_note"] = req.feedback_note

    tmp_meta = target_meta.with_name(f".{target_meta.name}.tmp")
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp_meta.replace(target_meta)

    try:
        get_durable_store().record_approval(
            product_id=safe_pid,
            seller_id=seller_id,
            approval_status=status_str,
            asset_id=meta_data.get("asset_id"),
            feedback_note=req.feedback_note,
        )
    except Exception as exc:
        logger.warning(f"Could not record approval in DurableStore: {exc}")

    return SellerApprovalResponse(
        product_id=safe_pid,
        asset_id=meta_data.get("asset_id", ""),
        status=status_str,
        message="Seller approval successfully locked into Product Master audit history."
        if req.seller_approved else "Listing marked as rejected by seller.",
        audit_file_updated=True
    )

@app.post(
    "/v1/products/process-sync",
    response_model=SyncProcessResponse,
    status_code=status.HTTP_200_OK,
    tags=["Product Image Intelligence"]
)
@app.post(
    "/api/v1/bpp/studio-image",
    response_model=SyncProcessResponse,
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Product Image Intelligence"]
)
async def process_studio_image_sync(
    request: Request,
    file: UploadFile = File(..., description="Raw smartphone photograph"),
    catalog_id: Optional[str] = Form(None, description="Catalog / Product ID"),
    force: bool = Form(True, description="Force bypass quality gate advisory")
):
    """
    Direct synchronous studio image generation endpoint for Flutter's ImageService.createStudioImage().
    Runs BiRefNet matting, polish, and grounded shadow composite in ~1.1s.
    """
    catalog_id = catalog_id or f"craft_{uuid.uuid4().hex[:10]}"
    try:
        catalog_id = safe_path_segment(catalog_id, "catalog_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    base_url = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https" and base_url.startswith("http://"):
        base_url = "https://" + base_url[len("http://"):]
    suffix = Path(file.filename or "photo.jpg").suffix or ".jpg"

    temp_dir = CONFIG.storage_root / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file = temp_dir / f"sync_{uuid.uuid4().hex[:12]}{suffix}"

    _save_upload_limited(file, temp_file, MAX_IMAGE_UPLOAD_BYTES)

    try:
        engine = get_pipeline_engine()
        loop = asyncio.get_running_loop()
        res: PipelineExecutionResult = await loop.run_in_executor(
            executor, lambda: engine.process_single(temp_file, product_id=catalog_id, force=force)
        )

        p_market = Path(res.marketplace_image_path) if res.marketplace_image_path else None
        p_orig = Path(res.original_path) if res.original_path else None
        p_thumb = Path(res.thumbnail_path) if res.thumbnail_path else None

        studio_url = f"{base_url}/storage/{p_market.relative_to(CONFIG.storage_root).as_posix()}" if p_market else ""
        raw_url = f"{base_url}/storage/{p_orig.relative_to(CONFIG.storage_root).as_posix()}" if p_orig else ""
        thumb_url = f"{base_url}/storage/{p_thumb.relative_to(CONFIG.storage_root).as_posix()}" if p_thumb else ""

        if res.status == "COMPLETED":
            _maybe_auto_trigger_system2(
                product_id=catalog_id,
                front_path=res.marketplace_image_path or res.cutout_path or res.original_path,
            )

        return SyncProcessResponse(
            status=res.status,
            catalog_id=catalog_id,
            asset_id=res.asset_id,
            raw_image_url=raw_url,
            studio_image_url=studio_url,
            thumbnail_url=thumb_url,
            quality_code=res.quality_code,
            seller_message=res.seller_message,
            bounding_box=list(res.bounding_box),
            fidelity=FidelityInfo(
                delta_e00=res.delta_e00,
                boundary_f1=res.boundary_f1,
                mask_iou=res.mask_iou,
                segmentation_evaluated=res.segmentation_evaluated,
                metric_note=res.metric_note,
                verified=(res.status == "COMPLETED"),
            ),
            latency_ms=res.total_latency_ms
        )
    finally:
        if temp_file.exists():
            temp_file.unlink()

@app.post(
    "/api/v1/bpp/upload-image",
    response_model=BppUploadImageResponse,
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Product Image Intelligence"]
)
async def bpp_upload_image(
    request: Request,
    file: UploadFile = File(..., description="Raw smartphone photograph or craft photo"),
    catalog_id: Optional[str] = Form(None, description="Catalog / Product identifier"),
    image_type: str = Form("studio", description="Image type: studio, raw, or gallery_X"),
    force: bool = Form(True, description="Bypass quality gate advisory warnings")
):
    """
    Direct bridge endpoint for Flutter mobile app (lib/services/api_service.dart).
    - When image_type == 'studio': executes BiRefNet matting, polish, and grounded canvas rendering.
    - When image_type == 'raw' or gallery: securely persists raw image in Product Master.
    Returns HTTP 200 with public URL formatted for Flutter's Image.network.
    """
    catalog_id = catalog_id or f"craft_{uuid.uuid4().hex[:10]}"
    try:
        catalog_id = safe_path_segment(catalog_id, "catalog_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    base_url = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https" and base_url.startswith("http://"):
        base_url = "https://" + base_url[len("http://"):]
    suffix = Path(file.filename or "photo.jpg").suffix or ".jpg"

    temp_dir = CONFIG.storage_root / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file = temp_dir / f"bpp_{uuid.uuid4().hex[:12]}{suffix}"

    _save_upload_limited(file, temp_file, MAX_IMAGE_UPLOAD_BYTES)

    try:
        engine = get_pipeline_engine()
        image_type_norm = (image_type or "studio").strip().lower()
        is_studio_or_gallery = (
            image_type_norm == "studio" or image_type_norm.startswith("gallery")
        )
        if is_studio_or_gallery:
            loop = asyncio.get_running_loop()
            res: PipelineExecutionResult = await loop.run_in_executor(
                executor, lambda: engine.process_single(temp_file, product_id=catalog_id, force=force)
            )

            p_market = Path(res.marketplace_image_path) if res.marketplace_image_path else None
            p_orig = Path(res.original_path) if res.original_path else None
            p_thumb = Path(res.thumbnail_path) if res.thumbnail_path else None

            studio_url = f"{base_url}/storage/{p_market.relative_to(CONFIG.storage_root).as_posix()}" if p_market else ""
            raw_url = f"{base_url}/storage/{p_orig.relative_to(CONFIG.storage_root).as_posix()}" if p_orig else ""
            thumb_url = f"{base_url}/storage/{p_thumb.relative_to(CONFIG.storage_root).as_posix()}" if p_thumb else ""

            logger.info(
                "[bpp_upload_image] catalog_id=%s image_type=%s mode=STUDIO_PROCESSED status=%s studio_url=%s",
                catalog_id,
                image_type,
                res.status,
                studio_url,
            )

            if res.status == "COMPLETED" and image_type_norm == "studio":
                _maybe_auto_trigger_system2(
                    product_id=catalog_id,
                    front_path=res.marketplace_image_path or res.cutout_path or res.original_path,
                )

            return BppUploadImageResponse(
                status="UPLOADED",
                url=studio_url,
                filename=file.filename or f"{catalog_id}_{image_type_norm}.webp",
                image_type=image_type,
                storage="system1_product_master",
                asset_id=res.asset_id,
                catalog_id=catalog_id,
                raw_image_url=raw_url,
                studio_image_url=studio_url,
                thumbnail_url=thumb_url,
                quality_code=res.quality_code,
                seller_message=res.seller_message
            )
        else:
            asset_id = f"asset_{uuid.uuid4().hex[:12]}"
            dest_path, file_hash = engine.master_manager.store_original(catalog_id, temp_file, asset_id)
            rel_path = dest_path.relative_to(CONFIG.storage_root).as_posix()
            public_url = f"{base_url}/storage/{rel_path}"

            return BppUploadImageResponse(
                status="UPLOADED",
                url=public_url,
                filename=file.filename or f"{catalog_id}_{image_type}{suffix}",
                image_type=image_type,
                storage="system1_product_master",
                asset_id=asset_id,
                catalog_id=catalog_id,
                raw_image_url=public_url,
                studio_image_url=public_url,
                thumbnail_url=public_url,
                quality_code="OK",
                seller_message="Raw original asset securely persisted in Product Master."
            )
    finally:
        if temp_file.exists():
            temp_file.unlink()

@app.post(
    "/api/v1/bpp/publish",
    response_model=PublishResponse,
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Local Listing Persistence"]
)
async def publish_artisan_listing(
    listing: ArtisanListingPayload,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """
    Persists a seller-confirmed listing locally inside the demo store.
    Does NOT submit to an external ONDC Beckn gateway.
    """
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        cid = safe_path_segment(listing.catalog_id, "catalog_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    existing = CATALOG_DB.get(cid) or get_durable_store().get_listing(cid)
    if existing and existing.get("seller_id") and existing.get("seller_id") != caller_seller:
        raise HTTPException(status_code=403, detail="Cannot overwrite another seller's listing.")

    owner_seller = caller_seller if x_seller_id else (listing.seller_id or caller_seller)
    payload_dict = listing.model_dump()
    payload_dict["catalog_id"] = cid
    payload_dict["seller_id"] = owner_seller
    payload_dict["status"] = "LOCAL_LISTING_SAVED"
    payload_dict["external_marketplace_status"] = "NOT_SUBMITTED"
    payload_dict["saved_at_iso"] = datetime.now(timezone.utc).isoformat()

    CATALOG_DB[cid] = payload_dict
    _save_catalog_store()
    get_durable_store().upsert_listing(
        catalog_id=cid,
        seller_id=owner_seller,
        status="LOCAL_LISTING_SAVED",
        listing=payload_dict,
        external_marketplace_status="NOT_SUBMITTED",
    )

    # Also update Product Master metadata if bundle already exists
    meta_dir = resolve_within_base(CONFIG.storage_root / "products", cid, "metadata")
    if meta_dir.exists():
        meta_files = list(meta_dir.glob("*_metadata.json"))
        if meta_files:
            latest_meta = max(meta_files, key=lambda p: p.stat().st_mtime)
            try:
                with open(latest_meta, "r", encoding="utf-8") as f:
                    meta_data = json.load(f)
                meta_data["seller_approval_status"] = "LOCAL_LISTING_SAVED"
                meta_data["external_marketplace_status"] = "NOT_SUBMITTED"
                meta_data["seller_approval_timestamp"] = datetime.now(timezone.utc).isoformat()
                meta_data["local_listing_payload"] = payload_dict
                tmp_meta = latest_meta.with_name(f".{latest_meta.name}.tmp")
                with open(tmp_meta, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                tmp_meta.replace(latest_meta)
            except Exception as e:
                logger.warning(f"Could not update product metadata for {cid}: {e}")

    logger.info(f"Listing '{listing.title_en}' ({cid}) saved locally (external_marketplace_status=NOT_SUBMITTED).")
    return PublishResponse(
        status="LOCAL_LISTING_SAVED",
        external_marketplace_status="NOT_SUBMITTED",
        message=f"Listing '{listing.title_en}' saved locally (not submitted to external ONDC network).",
        catalog_id=cid,
        artisan=listing.artisan_name,
        fair_price_inr=listing.fair_price,
        raw_image_url=listing.raw_image_url,
        studio_image_url=listing.studio_image_url,
    )

@app.get(
    "/api/v1/bpp/listings",
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Local Listing Persistence"]
)
async def fetch_published_listings(
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Fetch local saved listings (scoped to X-Seller-Id when provided)."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key) if (x_seller_id or os.getenv("BAZARSETU_API_KEY")) else None
    merged: Dict[str, Dict] = dict(CATALOG_DB)
    for rec in get_durable_store().list_listings():
        cid = rec.get("catalog_id")
        if cid and cid not in merged:
            merged[cid] = rec
    active = [
        item for item in merged.values()
        if item.get("status") in ("LOCAL_LISTING_SAVED", "PUBLISHED")
        and (caller_seller is None or item.get("seller_id") == caller_seller)
    ]
    return {
        "count": len(active),
        "listings": active
    }

@app.get(
    "/api/v1/bpp/listings/{catalog_id}",
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Local Listing Persistence"]
)
async def fetch_single_listing(
    catalog_id: str,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Fetch single listing by ID."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key) if (x_seller_id or os.getenv("BAZARSETU_API_KEY")) else None
    item = CATALOG_DB.get(catalog_id) or get_durable_store().get_listing(catalog_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Listing '{catalog_id}' not found.")
    if caller_seller and item.get("seller_id") and item.get("seller_id") != caller_seller:
        raise HTTPException(status_code=403, detail="Access to another seller's listing is forbidden.")
    return item

@app.post(
    "/api/v1/bpp/listings/{catalog_id}/unlist",
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Local Listing Persistence"]
)
async def unlist_artisan_listing(
    catalog_id: str,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Reverts a local listing to UNLISTED / Draft."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    item = CATALOG_DB.get(catalog_id) or get_durable_store().get_listing(catalog_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Listing '{catalog_id}' not found.")
    if item.get("seller_id") and item.get("seller_id") != caller_seller:
        raise HTTPException(status_code=403, detail="Cannot unlist another seller's listing.")
    item["status"] = "UNLISTED"
    CATALOG_DB[catalog_id] = item
    _save_catalog_store()
    get_durable_store().upsert_listing(
        catalog_id=catalog_id,
        seller_id=item.get("seller_id", caller_seller),
        status="UNLISTED",
        listing=item,
        external_marketplace_status=item.get("external_marketplace_status", "NOT_SUBMITTED"),
    )
    return {
        "status": "UNLISTED",
        "catalog_id": catalog_id,
        "message": "Listing unlisted locally and reverted to draft."
    }

@app.delete(
    "/api/v1/bpp/listings/{catalog_id}",
    status_code=status.HTTP_200_OK,
    tags=["Artisan App", "Local Listing Persistence"]
)
async def delete_artisan_listing(
    catalog_id: str,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> dict:
    """Permanently deletes local listing."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    item = CATALOG_DB.get(catalog_id) or get_durable_store().get_listing(catalog_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Listing '{catalog_id}' not found.")
    if item.get("seller_id") and item.get("seller_id") != caller_seller:
        raise HTTPException(status_code=403, detail="Cannot delete another seller's listing.")
    CATALOG_DB.pop(catalog_id, None)
    _save_catalog_store()
    get_durable_store().delete_listing(catalog_id)
    return {"status": "REMOVED", "catalog_id": catalog_id}

@app.post(
    "/api/v1/bpp/products/{product_id}/approve",
    response_model=SellerApprovalResponse,
    tags=["Artisan App"]
)
def bpp_approve_product_listing(product_id: str, req: SellerApprovalRequest):
    """BPP alias for Seller 'Sahi Hai' approval."""
    return approve_product_listing(product_id, req)

@app.post(
    "/api/v1/bpp/jobs/{job_id}/refine",
    response_model=JobStatusResponse,
    tags=["Artisan App"]
)
def bpp_refine_segmentation(job_id: str, req: TapRefineRequest):
    """BPP alias for SAM 2 tap coordinate refinement."""
    return refine_segmentation(job_id, req)


# ─────────────────────────────────────────────────────────────────────────────
# System 2 (Visual Catalog Intelligence - GPU 1 + SigLIP GPU 0)
# ─────────────────────────────────────────────────────────────────────────────


def _safe_product_subpath(product_id: str, *subparts: str) -> Path:
    """Resolve a product directory/file strictly under CONFIG.storage_root/products."""
    products_base = os.path.realpath(os.path.abspath(str(CONFIG.storage_root / "products")))
    safe_pid = safe_path_segment(product_id, "product_id")
    safe_subs = [safe_path_segment(p, "subpath") for p in subparts]
    fullpath = os.path.normpath(os.path.join(products_base, safe_pid, *safe_subs))
    if not fullpath.startswith(products_base + os.sep):
        raise ValueError(f"Unsafe product path: {fullpath}")
    return Path(fullpath)


def _resolve_system2_views(product_id: str, explicit_views: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Locate Stage G marketplace/cutout images for System 2 inspection."""
    if explicit_views:
        return dict(explicit_views)

    product_root = _safe_product_subpath(product_id)
    for folder_name in ("marketplace", "cutouts", "original"):
        sub = product_root / folder_name
        if sub.exists():
            candidates = sorted(
                [p for p in sub.iterdir() if p.is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                return {"front_view": str(candidates[0])}

    raise FileNotFoundError(
        f"No studio or cutout views found for product_id='{product_id}' under {product_root}"
    )


async def _execute_system2_pipeline(product_id: str, req: System2AnalyzeRequest) -> None:
    """
    Execute System 2 end-to-end safely:
      1. Serialize Gemma 4 12B inference + optional high-res escalation behind GPU 1 asyncio.Lock
      2. Run Step 5 ONDC Taxonomy Grounding + Step 6 SigLIP duplicate check on GPU 0
      3. Persist result into SYSTEM2_JOBS_DB & Product Master metadata
    """
    job_entry = SYSTEM2_JOBS_DB.setdefault(
        product_id,
        {
            "product_id": product_id,
            "status": System2JobState.QUEUED,
            "created_at_iso": datetime.now(timezone.utc).isoformat(),
        },
    )
    job_entry["status"] = System2JobState.PROCESSING
    job_entry["error"] = None

    try:
        views = _resolve_system2_views(product_id, req.views)
        front_path = views.get("front_view") or next(iter(views.values()))
        loop = asyncio.get_running_loop()
        engine = get_system2_engine()

        def _gpu1_predict_and_escalate():
            raw_dict = engine.predict(product_id=product_id, views=views)
            pred = ProductIntelligenceOutput.model_validate(raw_dict)
            did_escalate = False
            if req.run_escalation and should_escalate_label(pred):
                pred, did_escalate = escalate_label_inspection(
                    product_id=product_id,
                    initial_output=pred,
                    engine=engine,
                    storage_root=CONFIG.storage_root,
                    fallback_view_path=front_path,
                )
            return pred, did_escalate

        # Critical guardrail: llama_cpp.Llama is NOT thread-safe -> hold GPU 1 lock
        gpu1_lock = _get_system2_gpu1_lock()
        async with gpu1_lock:
            pred, did_escalate = await loop.run_in_executor(
                system2_executor, _gpu1_predict_and_escalate
            )

        # Step 5: ONDC Taxonomy Grounding + Step 6 Duplicate Search on GPU 0
        grounder = get_taxonomy_grounder()
        visual_idx = get_visual_index()

        def _gpu0_ground_and_index():
            siglip_emb = None
            export_domain = pred.ondc_taxonomy.domain_code.to_gateway_domain(
                translate_home_decor=req.translate_home_decor_for_gateway
            )
            grounded_pred = pred
            try:
                ground_res = grounder.ground(
                    pred,
                    front_image_path=front_path,
                    translate_home_decor_for_gateway=req.translate_home_decor_for_gateway,
                    compute_priors=True,
                )
            except Exception as exc:
                logger.warning("Taxonomy grounding prior step skipped for %s: %s", product_id, exc)
                ground_res = grounder.ground(
                    pred,
                    translate_home_decor_for_gateway=req.translate_home_decor_for_gateway,
                    compute_priors=False,
                )
            grounded_pred = ground_res.output
            export_domain = ground_res.export_domain_code
            siglip_emb = ground_res.image_embedding

            dup_matches: List[DuplicateCandidateInfo] = []
            if req.run_duplicate_check:
                try:
                    dup_res, _ = visual_idx.index_and_search(
                        product_id=product_id,
                        image_source=front_path,
                        image_embedding=siglip_emb,
                        metadata={
                            "title_en": grounded_pred.product_identity.catalog_title_en,
                            "category": grounded_pred.ondc_taxonomy.category,
                            "domain_code": export_domain,
                        },
                    )
                    dup_matches = [
                        DuplicateCandidateInfo(
                            product_id=m.product_id,
                            similarity=m.similarity,
                            title_en=m.title_en,
                            category=m.category,
                            domain_code=m.domain_code,
                            thumbnail_url=m.thumbnail_url,
                        )
                        for m in dup_res.matches
                    ]
                except Exception as exc:
                    logger.warning("Duplicate visual search skipped for %s: %s", product_id, exc)
            mcqs = generate_product_mcqs(grounded_pred, grounding=ground_res)
            return grounded_pred, export_domain, dup_matches, mcqs

        grounded_pred, export_domain, dup_matches, mcqs = await loop.run_in_executor(
            executor, _gpu0_ground_and_index
        )

        # Persist alongside Product Master metadata
        meta_dir = _safe_product_subpath(product_id, "metadata")
        meta_dir.mkdir(parents=True, exist_ok=True)
        s2_meta_path = _safe_product_subpath(product_id, "metadata", "system2_intelligence.json")
        s2_meta_path.write_text(
            json.dumps(
                {
                    "product_id": product_id,
                    "export_domain_code": export_domain,
                    "escalated": did_escalate,
                    "duplicate_matches": [m.model_dump() for m in dup_matches],
                    "verification_questions": [q.model_dump(mode="json") for q in mcqs],
                    "catalog_specs": {},
                    "result": grounded_pred.model_dump(mode="json"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        job_entry.update(
            {
                "status": System2JobState.COMPLETED,
                "completed_at_iso": datetime.now(timezone.utc).isoformat(),
                "error": None,
                "escalated": did_escalate,
                "export_domain_code": export_domain,
                "needs_seller_review": list(grounded_pred.audit_telemetry.needs_seller_review),
                "duplicate_matches": dup_matches,
                "verification_questions": mcqs,
                "catalog_specs": {},
                "result": grounded_pred,
            }
        )
        logger.info(
            "System 2 completed %s -> domain=%s review=%s duplicates=%d escalated=%s",
            product_id,
            export_domain,
            job_entry["needs_seller_review"],
            len(dup_matches),
            did_escalate,
        )
    except Exception as exc:
        logger.exception("System 2 pipeline failed for %s: %s", product_id, exc)
        job_entry.update(
            {
                "status": System2JobState.FAILED,
                "completed_at_iso": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
            }
        )


def _schedule_system2_background(product_id: str, req: System2AnalyzeRequest, from_thread: bool = False) -> Dict:
    """Register queued state (deduplicating active runs) and dispatch async task."""
    existing = SYSTEM2_JOBS_DB.get(product_id)
    if existing and not req.force and existing.get("status") in (
        System2JobState.QUEUED,
        System2JobState.PROCESSING,
    ):
        return existing

    entry = {
        "product_id": product_id,
        "status": System2JobState.QUEUED,
        "created_at_iso": datetime.now(timezone.utc).isoformat(),
        "completed_at_iso": None,
        "error": None,
        "escalated": False,
        "export_domain_code": None,
        "needs_seller_review": [],
        "duplicate_matches": [],
        "result": None,
    }
    SYSTEM2_JOBS_DB[product_id] = entry

    if from_thread:
        if MAIN_EVENT_LOOP is not None and MAIN_EVENT_LOOP.is_running():
            asyncio.run_coroutine_threadsafe(_execute_system2_pipeline(product_id, req), MAIN_EVENT_LOOP)
    else:
        task = asyncio.create_task(_execute_system2_pipeline(product_id, req))
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)
    return entry


def _maybe_auto_trigger_system2(product_id: str, front_path: Optional[str]) -> None:
    """Trigger System 2 asynchronously right after System 1 finishes when enabled."""
    if not front_path:
        return
    auto_enabled = os.getenv("SYSTEM2_AUTO_TRIGGER", "0") == "1" or (system2_engine is not None)
    if not auto_enabled:
        return
    try:
        req = System2AnalyzeRequest(product_id=product_id, views={"front_view": front_path})
        in_async = False
        try:
            asyncio.get_running_loop()
            in_async = True
        except RuntimeError:
            in_async = False
        _schedule_system2_background(product_id, req, from_thread=not in_async)
    except Exception as exc:
        logger.debug("Auto-trigger System 2 skipped for %s: %s", product_id, exc)


@app.post(
    "/api/v1/system2/analyze",
    response_model=System2AnalyzeResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["System 2 - Visual Catalog Intelligence"],
)
async def analyze_product_system2(req: System2AnalyzeRequest):
    """
    Queue GPU 1 Gemma 4 + GPU 0 SigLIP Visual Catalog Intelligence for a product.
    Safe against duplicate concurrent calls for the same product_id.
    """
    try:
        safe_pid = safe_path_segment(req.product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.views:
        for view_key, raw_view_path in req.views.items():
            _assert_within_storage_root(raw_view_path, field_name=f"views[{view_key}]")

    existing = SYSTEM2_JOBS_DB.get(safe_pid)
    if existing and not req.force and existing.get("status") in (
        System2JobState.QUEUED,
        System2JobState.PROCESSING,
    ):
        return System2AnalyzeResponse(
            product_id=safe_pid,
            status=existing["status"],
            deduplicated=True,
            message=f"System 2 analysis for '{safe_pid}' is already {existing['status'].value}.",
        )

    entry = _schedule_system2_background(safe_pid, req, from_thread=False)
    return System2AnalyzeResponse(
        product_id=safe_pid,
        status=entry["status"],
        deduplicated=False,
        message=f"System 2 analysis queued on GPU 1 for '{safe_pid}'.",
    )


@app.get(
    "/api/v1/system2/status/{product_id}",
    response_model=System2StatusResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 2 - Visual Catalog Intelligence"],
)
async def get_system2_status(product_id: str):
    """Poll System 2 enrichment status, ONDC taxonomy, certification seals, and seller review flags."""
    if product_id not in SYSTEM2_JOBS_DB:
        raise HTTPException(status_code=404, detail=f"No System 2 job found for product '{product_id}'.")
    entry = SYSTEM2_JOBS_DB[product_id]
    return System2StatusResponse(
        product_id=entry["product_id"],
        status=entry["status"],
        created_at_iso=entry["created_at_iso"],
        completed_at_iso=entry.get("completed_at_iso"),
        error=entry.get("error"),
        escalated=bool(entry.get("escalated", False)),
        export_domain_code=entry.get("export_domain_code"),
        needs_seller_review=list(entry.get("needs_seller_review") or []),
        duplicate_matches=list(entry.get("duplicate_matches") or []),
        verification_questions=list(entry.get("verification_questions") or []),
        catalog_specs=dict(entry.get("catalog_specs") or {}),
        result=entry.get("result"),
    )


@app.post(
    "/api/v1/system2/verify/{product_id}",
    response_model=System2VerifyQuestionsResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 2 - Visual Catalog Intelligence"],
)
async def verify_system2_mcqs(product_id: str, req: System2VerifyQuestionsRequest):
    """Apply seller MCQ confirmations & catalog answers onto System 2 intelligence."""
    entry = SYSTEM2_JOBS_DB.get(product_id)
    if not entry or entry.get("result") is None:
        raise HTTPException(
            status_code=404,
            detail=f"Completed System 2 output not found for product '{product_id}'.",
        )

    confirmed, new_specs = apply_mcq_answers(entry["result"], req.answers)
    merged_specs = dict(entry.get("catalog_specs") or {})
    merged_specs.update(new_specs)

    entry["result"] = confirmed
    entry["catalog_specs"] = merged_specs
    entry["needs_seller_review"] = list(confirmed.audit_telemetry.needs_seller_review)

    s2_meta_path = _safe_product_subpath(product_id, "metadata", "system2_intelligence.json")
    if s2_meta_path.exists():
        try:
            saved = json.loads(s2_meta_path.read_text(encoding="utf-8"))
            saved["result"] = confirmed.model_dump(mode="json")
            saved["catalog_specs"] = merged_specs
            s2_meta_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not update %s after MCQ verification: %s", s2_meta_path, exc)

    return System2VerifyQuestionsResponse(
        product_id=product_id,
        status=entry["status"],
        needs_seller_review=entry["needs_seller_review"],
        catalog_specs=merged_specs,
        result=confirmed,
    )


@app.post(
    "/api/v1/system2/search-duplicates",
    response_model=VisualDuplicateSearchResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 2 - Visual Catalog Intelligence"],
)
async def search_visual_duplicates(req: VisualDuplicateSearchRequest):
    """Search existing indexed seller products via GPU 0 SigLIP cosine similarity."""
    idx = get_visual_index()
    encoder = get_siglip_encoder()

    target_path: Optional[str] = req.image_path
    if target_path:
        target_path = str(_assert_within_storage_root(target_path, field_name="image_path"))
    pid = req.product_id or ""
    if not target_path and pid:
        try:
            resolved = _resolve_system2_views(pid, None)
            target_path = resolved.get("front_view")
        except FileNotFoundError:
            target_path = None

    if not target_path:
        raise HTTPException(
            status_code=400,
            detail="Provide image_path or a product_id with stored studio/cutout images.",
        )

    loop = asyncio.get_running_loop()
    emb = await loop.run_in_executor(executor, lambda: encoder.encode_image(target_path))
    dup_res = idx.search_similar(
        query_embedding=emb,
        query_product_id=pid,
        threshold=req.threshold,
        top_k=req.top_k,
    )
    return VisualDuplicateSearchResponse(
        product_id=pid,
        threshold=dup_res.threshold,
        has_duplicates=dup_res.has_duplicates,
        matches=[
            DuplicateCandidateInfo(
                product_id=m.product_id,
                similarity=m.similarity,
                title_en=m.title_en,
                category=m.category,
                domain_code=m.domain_code,
                thumbnail_url=m.thumbnail_url,
            )
            for m in dup_res.matches
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# System 3 (Voice Intelligence) & System 4 (Multimodal Fusion & Resolution)
# ─────────────────────────────────────────────────────────────────────────────


@app.post(
    "/api/v1/system3/voice/{product_id}",
    response_model=System3VoiceResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 3 - Voice Intelligence"],
)
async def process_system3_voice(
    product_id: str,
    files: List[UploadFile] = File(..., description="1 or more audio clips (.wav, .m4a, .ogg, .mp3)"),
    step_labels: Optional[List[str]] = Form(None, description="Optional step labels matching files: name|material|pricing|dimensions"),
):
    """
    Archive raw audio, run audio quality gate, transcribe via ASR, extract & normalize
    structured attributes, and persist metadata/system3_voice.json.
    """
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    temp_dir = CONFIG.storage_root / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_paths: List[Path] = []
    clip_inputs: List[UploadedClipInput] = []

    try:
        for idx, upload in enumerate(files):
            orig_name = Path(upload.filename or f"clip_{idx}.wav")
            ext = orig_name.suffix.lower() if orig_name.suffix else ".wav"
            tmp_path = temp_dir / f"s3_{safe_pid}_{uuid.uuid4().hex[:8]}{ext}"
            _save_upload_limited(upload, tmp_path, MAX_AUDIO_UPLOAD_BYTES)
            temp_paths.append(tmp_path)

            label: Optional[str] = None
            if step_labels and idx < len(step_labels):
                cleaned_label = step_labels[idx].strip()
                label = cleaned_label if cleaned_label else None

            clip_inputs.append(UploadedClipInput(source_path=tmp_path, step_label=label))

        engine = get_system3_engine()
        loop = asyncio.get_running_loop()

        try:
            rejected, segments, step_transcripts, detected_language = await loop.run_in_executor(
                executor,
                lambda: engine.archive_and_transcribe(safe_pid, clip_inputs),
            )
        except ASRTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc))
        except ASRUpstreamError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if rejected is not None:
            return System3VoiceResponse(
                product_id=safe_pid,
                status=rejected.status,
                quality_code=rejected.quality_code,
                seller_message=rejected.seller_message,
                result=rejected,
            )

        needs_gpu1 = (
            isinstance(engine.extractor, Gemma4VoiceExtractor)
            and engine.extractor.is_llm_ready
        )
        if needs_gpu1:
            gpu1_lock = _get_system2_gpu1_lock()
            async with gpu1_lock:
                out = await loop.run_in_executor(
                    system2_executor,
                    lambda: engine.extract_and_persist(
                        safe_pid, segments, step_transcripts, detected_language
                    ),
                )
        else:
            out = await loop.run_in_executor(
                executor,
                lambda: engine.extract_and_persist(
                    safe_pid, segments, step_transcripts, detected_language
                ),
            )

        return System3VoiceResponse(
            product_id=safe_pid,
            status=out.status,
            quality_code=out.quality_code,
            seller_message=out.seller_message,
            result=out,
        )
    finally:
        for p in temp_paths:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


@app.post(
    "/api/v1/system4/fuse/{product_id}",
    response_model=System4FuseResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 4 - Multimodal Fusion & Contradiction Detection"],
)
async def fuse_system4_product(product_id: str):
    """Fuse saved System 2 and/or System 3 outputs into system4_multimodal.json."""
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    loop = asyncio.get_running_loop()
    try:
        record = await loop.run_in_executor(
            executor,
            lambda: fuse_product_modalities(safe_pid, storage_root=CONFIG.storage_root),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return System4FuseResponse(product_id=safe_pid, result=record)


@app.post(
    "/api/v1/system4/resolve/{product_id}",
    response_model=System4ResolveResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 4 - Multimodal Fusion & Contradiction Detection"],
)
async def resolve_system4_conflicts(product_id: str, req: System4ResolveRequest):
    """Apply seller conflict resolutions onto system4_multimodal.json."""
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    loop = asyncio.get_running_loop()
    try:
        record = await loop.run_in_executor(
            executor,
            lambda: resolve_multimodal_record(
                safe_pid, req.answers, storage_root=CONFIG.storage_root
            ),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return System4ResolveResponse(product_id=safe_pid, result=record)


# ─────────────────────────────────────────────────────────────────────────────
# System 5 (Catalogue Drafts & Approval Gate), System 6 (Deterministic Pricing)
# & Phase 3 Observability
# ─────────────────────────────────────────────────────────────────────────────


def _load_or_fuse_system4(safe_pid: str) -> MultimodalProductRecord:
    s4_path = resolve_within_base(CONFIG.storage_root / "products", safe_pid, "metadata", "system4_multimodal.json")
    if s4_path.is_file():
        return MultimodalProductRecord.model_validate_json(s4_path.read_text(encoding="utf-8"))
    return fuse_product_modalities(safe_pid, storage_root=CONFIG.storage_root)


def _load_draft(safe_pid: str) -> Optional[CatalogueDraft]:
    stored = get_durable_store().get_draft(safe_pid)
    if stored is not None:
        return CatalogueDraft.model_validate(stored)
    draft_path = resolve_within_base(CONFIG.storage_root / "products", safe_pid, "metadata", "catalogue_draft.json")
    if draft_path.is_file():
        return CatalogueDraft.model_validate_json(draft_path.read_text(encoding="utf-8"))
    return None


@app.post(
    "/api/v1/drafts/{product_id}",
    response_model=DraftResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 5 - Catalogue Drafts & Local Approval"],
)
async def build_catalogue_draft(
    product_id: str,
    req: DraftBuildRequest,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Build or refresh a seller-editable catalogue draft from System 4 multimodal output."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    existing = _load_draft(safe_pid)
    if existing and existing.seller_id != caller_seller and x_seller_id:
        raise HTTPException(status_code=403, detail="Cannot modify another seller's draft.")

    try:
        s4_record = _load_or_fuse_system4(safe_pid)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    owner_seller = caller_seller if x_seller_id else (req.seller_id or caller_seller)
    draft = CatalogueDraftBuilder.build_from_multimodal(
        record=s4_record,
        seller_id=owner_seller,
        studio_image_url=req.studio_image_url,
        cost_input=req.cost_input,
        final_price_inr=req.final_price_inr,
        existing_draft=existing,
    )
    persist_draft_json(draft, storage_root=CONFIG.storage_root)
    get_durable_store().upsert_draft(
        product_id=safe_pid,
        seller_id=draft.seller_id,
        draft_version=draft.draft_version,
        status=draft.status,
        draft=draft.model_dump(mode="json"),
    )
    return DraftResponse(
        product_id=safe_pid,
        draft=draft,
        blockers=CatalogueDraftBuilder.get_save_blockers(draft),
    )


@app.get(
    "/api/v1/drafts/{product_id}",
    response_model=DraftResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 5 - Catalogue Drafts & Local Approval"],
)
async def get_catalogue_draft(
    product_id: str,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Fetch the current editable catalogue draft and its save blockers."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    draft = _load_draft(safe_pid)
    if draft is None:
        raise HTTPException(status_code=404, detail=f"No draft found for product '{safe_pid}'.")
    if x_seller_id and draft.seller_id != caller_seller:
        raise HTTPException(status_code=403, detail="Access to another seller's draft is forbidden.")

    return DraftResponse(
        product_id=safe_pid,
        draft=draft,
        blockers=CatalogueDraftBuilder.get_save_blockers(draft),
    )


@app.patch(
    "/api/v1/drafts/{product_id}",
    response_model=DraftResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 5 - Catalogue Drafts & Local Approval"],
)
async def edit_catalogue_draft(
    product_id: str,
    req: DraftEditRequest,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Apply seller edits/pricing updates to a draft, bumping draft_version and clearing stale approval."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    draft = _load_draft(safe_pid)
    if draft is None:
        raise HTTPException(status_code=404, detail=f"No draft found for product '{safe_pid}'.")
    if x_seller_id and draft.seller_id != caller_seller:
        raise HTTPException(status_code=403, detail="Cannot edit another seller's draft.")

    try:
        updated = CatalogueDraftBuilder.apply_seller_edits(draft, req.edits, cost_input=req.cost_input)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    persist_draft_json(updated, storage_root=CONFIG.storage_root)
    get_durable_store().upsert_draft(
        product_id=safe_pid,
        seller_id=updated.seller_id,
        draft_version=updated.draft_version,
        status=updated.status,
        draft=updated.model_dump(mode="json"),
    )
    return DraftResponse(
        product_id=safe_pid,
        draft=updated,
        blockers=CatalogueDraftBuilder.get_save_blockers(updated),
    )


@app.post(
    "/api/v1/drafts/{product_id}/approve",
    response_model=DraftResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 5 - Catalogue Drafts & Local Approval"],
)
async def approve_catalogue_draft(
    product_id: str,
    req: DraftApproveRequest,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Explicitly approve the current draft_version if required fields & blocking conflicts are clear."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    draft = _load_draft(safe_pid)
    if draft is None:
        raise HTTPException(status_code=404, detail=f"No draft found for product '{safe_pid}'.")
    if x_seller_id and draft.seller_id != caller_seller:
        raise HTTPException(status_code=403, detail="Cannot approve another seller's draft.")

    try:
        approved = CatalogueDraftBuilder.approve_draft(draft, expected_version=req.expected_version)
    except PublishGateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "Draft cannot be approved yet.", "blockers": exc.blockers},
        )

    persist_draft_json(approved, storage_root=CONFIG.storage_root)
    store = get_durable_store()
    store.upsert_draft(
        product_id=safe_pid,
        seller_id=approved.seller_id,
        draft_version=approved.draft_version,
        status=approved.status,
        draft=approved.model_dump(mode="json"),
    )
    store.record_approval(
        product_id=safe_pid,
        seller_id=approved.seller_id,
        approval_status=approved.status,
        feedback_note=f"Approved draft_version={approved.draft_version}",
    )
    return DraftResponse(product_id=safe_pid, draft=approved, blockers=[])


@app.post(
    "/api/v1/drafts/{product_id}/save-local",
    response_model=LocalListingSaveResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 5 - Catalogue Drafts & Local Approval"],
)
async def save_approved_draft_locally(
    product_id: str,
    x_seller_id: Optional[str] = Header(default=None, alias="X-Seller-Id"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Idempotently save an approved draft as a LOCAL_LISTING_SAVED record (external status: NOT_SUBMITTED)."""
    caller_seller = _resolve_seller_id(x_seller_id, x_api_key)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    draft = _load_draft(safe_pid)
    if draft is None:
        raise HTTPException(status_code=404, detail=f"No draft found for product '{safe_pid}'.")
    if x_seller_id and draft.seller_id != caller_seller:
        raise HTTPException(status_code=403, detail="Cannot save another seller's draft.")

    try:
        listing = CatalogueDraftBuilder.finalize_local_listing(draft)
    except PublishGateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "Draft cannot be saved locally yet.", "blockers": exc.blockers},
        )

    listing_dict = listing.model_dump(mode="json")
    CATALOG_DB[safe_pid] = listing_dict
    _save_catalog_store()

    saved_draft = draft.model_copy(update={"status": "LOCAL_LISTING_SAVED"})
    persist_draft_json(saved_draft, storage_root=CONFIG.storage_root)

    store = get_durable_store()
    store.upsert_draft(
        product_id=safe_pid,
        seller_id=saved_draft.seller_id,
        draft_version=saved_draft.draft_version,
        status=saved_draft.status,
        draft=saved_draft.model_dump(mode="json"),
    )
    store.upsert_listing(
        catalog_id=safe_pid,
        seller_id=listing.seller_id,
        status=listing.status,
        listing=listing_dict,
        external_marketplace_status=listing.external_marketplace_status,
    )
    return LocalListingSaveResponse(
        status=listing.status,
        external_marketplace_status=listing.external_marketplace_status,
        listing=listing,
    )


@app.post(
    "/api/v1/pricing/calculate",
    response_model=PricingCalculateResponse,
    status_code=status.HTTP_200_OK,
    tags=["System 6 - Deterministic Pricing"],
)
async def calculate_deterministic_pricing(req: PricingCalculateRequest):
    """Calculate deterministic production cost, minimum sustainable price, and recommended margin."""
    summary = calculate_pricing(req.cost_input)
    tiers = (
        calculate_bulk_tiers(
            unit_price_inr=summary.recommended_price_inr,
            minimum_sustainable_price_inr=summary.minimum_sustainable_price_inr,
        )
        if req.include_bulk_tiers
        else None
    )
    return PricingCalculateResponse(pricing=summary, bulk_tiers=tiers)


@app.get(
    "/api/v1/observability/events",
    response_model=ObservabilityEventsResponse,
    status_code=status.HTTP_200_OK,
    tags=["Observability"],
)
async def list_observability_events(
    product_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """Return recent persisted inference/pipeline observability events."""
    _check_api_key(x_api_key)
    events = get_durable_store().list_events(product_id=product_id, limit=limit)
    return ObservabilityEventsResponse(count=len(events), events=events)



