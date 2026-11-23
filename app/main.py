from __future__ import annotations

import logging
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.cameras import CameraConfig, CameraRegion, CameraService
from app.config import Settings
from app.domain import ANPRResult
from app.http import RequestGuard
from app.intelligence import VehicleIntelligence
from app.ocr_review import OCRReviewStore
from app.ocr_review_api import mount_review_routes
from app.parking_advice import ParkingAdvice
from app.safety import SafetyService
from app.safety_api import safety_router
from app.safety_worker import SafetyWorker
from app.system_status import SystemMonitor
from app.track_api import tracking_router

if TYPE_CHECKING:
    import numpy as np

    from app.pipeline import ANPRPipeline
from app.parking import ParkingStore


class ParkingSpotRequest(BaseModel):
    spot_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    bbox: list[int] = Field(min_length=4, max_length=4)
    ownership_status: str = "available"
    hourly_rate: int = Field(default=0, ge=0)


class VehicleAssignmentRequest(BaseModel):
    plate: str = Field(min_length=1)
    vehicle_make: str = Field(min_length=1)


class ContractRequest(BaseModel):
    spot_id: str = Field(min_length=1)
    contract_type: str
    customer_name: str = Field(min_length=1)
    customer_phone: str | None = None
    plate: str = Field(min_length=1)
    vehicle_make: str = Field(min_length=1)
    start_date: str
    end_date: str | None = None
    monthly_rate: int = Field(default=0, ge=0)
    deposit: int = Field(default=0, ge=0)


class PaymentRequest(BaseModel):
    session_id: int
    payment_method: str = "cash"
    amount: int | None = Field(default=None, ge=0)


class DepartureReviewRequest(BaseModel):
    action: Literal["confirm", "dismiss"]
    reviewed_by: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)
    ended_at: datetime | None = None
    confirmed: bool = Field(default=False, strict=True)


class DemoObservationRequest(BaseModel):
    spot_id: str = Field(min_length=1)
    plate: str | None = None
    observed_at: str | None = None


class RenewalRequest(BaseModel):
    end_date: str


class ContractInvoiceRequest(BaseModel):
    period: str


class InvoicePaymentRequest(BaseModel):
    payment_method: str = "cash"


class CameraRegionRequest(BaseModel):
    spot_id: str = Field(min_length=1)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    polygon: list[tuple[float, float]] | None = Field(default=None, min_length=3, max_length=8)


class CameraRequest(BaseModel):
    camera_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    source_type: str
    source: str | None = Field(default=None, min_length=1, max_length=2048)
    regions: list[CameraRegionRequest] = Field(default_factory=list, max_length=100)
    autostart: bool = False


class PipelineProvider:
    """Load model weights only when the first recognition request arrives."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._pipeline: ANPRPipeline | None = None
        self._lock = threading.RLock()
        self._executor: ThreadPoolExecutor | None = None

    def get(self) -> ANPRPipeline:
        with self._lock:
            if self._pipeline is None:
                from app.factory import create_pipeline

                try:
                    self._pipeline = create_pipeline(self.settings)
                except Exception as exc:
                    logging.getLogger(__name__).exception("Unable to initialize ANPR models")
                    raise RuntimeError("Unable to load AI checkpoints; check model paths and dependencies") from exc
            return self._pipeline

    def recognize(self, image: np.ndarray) -> ANPRResult:
        """Use one stable model thread across camera restarts and upload requests."""
        with self._lock:
            pipeline = self.get()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parking-inference")
            return self._executor.submit(pipeline.recognize, image).result()

    def close(self) -> None:
        """Release the inference worker; a later recognition may start a new worker."""
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def decode_image(payload: bytes, *, max_pixels: int = 20_000_000) -> np.ndarray:
    import cv2
    import numpy as np

    if not payload:
        raise ValueError("Request body is not a valid image")
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(BytesIO(payload)) as header:
            if header.width * header.height > max_pixels:
                raise ValueError("Image exceeds the configured pixel limit")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Request body is not a valid image or supported format") from exc
    try:
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Request body is not a valid image") from exc
    if image is None:
        raise ValueError("Request body is not a valid image")
    return image


def create_app(provider: PipelineProvider | None = None, parking_store: ParkingStore | None = None) -> FastAPI:
    provider = provider or PipelineProvider()
    settings = provider.settings
    parking_store = parking_store or ParkingStore(
        settings.parking_database_path,
        detection_confidence=settings.detection_confidence,
        ocr_confidence=settings.ocr_confidence,
    )
    intelligence = VehicleIntelligence(parking_store, settings)
    cameras = CameraService(parking_store, provider, settings, intelligence=intelligence)

    safety = SafetyService(parking_store, settings.ocr_review_root)
    safety.interval = settings.camera_interval
    safety.worker = SafetyWorker(
        safety, Path(os.getenv("SAFETY_DETECTOR_WEIGHTS", "models/public/fire-smoke-yolov8n.pt"))
    )
    cameras.safety = safety
    advice = ParkingAdvice(parking_store, cameras, safety)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from starlette.concurrency import run_in_threadpool

        safety.cleanup()
        # Restore opt-in model state before autostarting cameras.
        if any(z.get("enabled", True) and {"fire", "smoke"}.intersection(z["rules"]) for z in safety.zones()):
            try:
                safety.worker.load()
            except Exception as exc:
                safety.worker.error = type(exc).__name__
        intelligence.start()
        await run_in_threadpool(cameras.startup)
        try:
            yield
        finally:
            await run_in_threadpool(cameras.shutdown)
            await run_in_threadpool(safety.worker.shutdown)
            await run_in_threadpool(safety.shutdown)
            await run_in_threadpool(advice.pool.shutdown, True)
            await run_in_threadpool(intelligence.shutdown)
            await run_in_threadpool(provider.close)

    app = FastAPI(
        title="License Plate Detection and OCR API",
        version="1.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestGuard, api_key=settings.api_key, max_bytes=settings.max_request_bytes)
    app.include_router(tracking_router(cameras, intelligence))
    app.include_router(safety_router(cameras, safety, advice, decode_image))
    app.state.safety = safety
    app.state.advice = advice
    app.state.cameras = cameras
    app.state.intelligence = intelligence
    app.state.parking_store = parking_store
    app.state.provider = provider
    app.state.ocr_review = OCRReviewStore(parking_store, settings.ocr_review_root)
    mount_review_routes(app, app.state.ocr_review)
    monitor = SystemMonitor()

    @app.get("/parking/system/health")
    def system_health():
        data = monitor.snapshot(provider, cameras, intelligence, parking_store)
        data["safety"] = safety.status()
        if (
            any(z.get("enabled", True) and {"smoke", "fire"}.intersection(z["rules"]) for z in safety.zones())
            and not data["safety"]["ready"]
        ):
            data["warnings"].append("Fire/smoke analysis unavailable; danger state is unverified")
            data["status"] = "degraded"
        if data["safety"].get("behavior_error"):
            data["warnings"].append("Safety rule processing failed; incident state is unverified")
            data["status"] = "degraded"
        return data

    @app.get("/parking/departures")
    def departure_reviews(pending_only: bool = True):
        return parking_store.departure_reviews(pending_only=pending_only)

    @app.post("/parking/departures/{review_id}/resolve")
    def resolve_departure(review_id: int, payload: DepartureReviewRequest):
        if not payload.confirmed:
            raise HTTPException(400, "Confirm that you checked the departure before resolving it")
        try:
            return parking_store.resolve_departure(review_id, **payload.model_dump(exclude={"confirmed"}))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    dashboard_path = Path(__file__).resolve().parent.parent / "frontend"
    if dashboard_path.exists():
        app.mount("/dashboard", StaticFiles(directory=dashboard_path, html=True), name="dashboard")

    @app.get("/", include_in_schema=False)
    def homepage():
        return RedirectResponse("/dashboard/")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "models_loaded": provider._pipeline is not None,
            "ocr_backend": settings.ocr_backend,
            "detector_weights_found": provider.settings.detector_weights.exists(),
            "ocr_weights_found": provider.settings.ocr_weights.exists(),
            "vehicle_weights_found": bool(settings.vehicle_weights and settings.vehicle_weights.is_file()),
        }

    @app.post("/recognize")
    def recognize(
        payload: Annotated[
            bytes,
            Body(media_type="application/octet-stream"),
        ],
    ) -> dict[str, object]:
        try:
            image = decode_image(payload, max_pixels=settings.max_image_pixels)
            return provider.recognize(image).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, RuntimeError, ImportError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/parking/spots")
    def list_parking_spots() -> list[dict[str, object]]:
        return parking_store.list_spots()

    @app.post("/parking/spots", status_code=201)
    def create_parking_spot(request: ParkingSpotRequest) -> dict[str, object]:
        try:
            return parking_store.create_spot(
                request.spot_id,
                request.name,
                tuple(request.bbox),
                ownership_status=request.ownership_status,
                hourly_rate=request.hourly_rate,
            )
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/parking/spots/{spot_id}/vehicle")
    def assign_parking_vehicle(spot_id: str, request: VehicleAssignmentRequest) -> dict[str, object]:
        try:
            return parking_store.assign_vehicle(spot_id, request.plate, request.vehicle_make)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/parking/spots/{spot_id}")
    def update_spot(spot_id: str, request: ParkingSpotRequest):
        try:
            return parking_store.update_spot(
                spot_id, name=request.name, bbox=tuple(request.bbox), hourly_rate=request.hourly_rate
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/parking/spots/{spot_id}/session")
    def get_parking_session(spot_id: str) -> dict[str, object] | None:
        try:
            parking_store.get_spot(spot_id)
            return parking_store.active_session(spot_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/parking/alerts")
    def list_parking_alerts(unresolved_only: bool = False) -> list[dict[str, object]]:
        return parking_store.list_alerts(unresolved_only=unresolved_only)

    @app.post("/parking/alerts/{alert_id}/resolve")
    def resolve_parking_alert(alert_id: int) -> dict[str, object]:
        try:
            return parking_store.resolve_alert(alert_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/parking/contracts")
    def list_parking_contracts(active_only: bool = False) -> list[dict[str, object]]:
        return parking_store.list_contracts(active_only=active_only)

    @app.post("/parking/contracts", status_code=201)
    def create_parking_contract(request: ContractRequest) -> dict[str, object]:
        try:
            return parking_store.create_contract(**request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/parking/contracts/{contract_id}/renew")
    def renew_contract(contract_id: int, request: RenewalRequest):
        try:
            return parking_store.renew_contract(contract_id, request.end_date)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/parking/contracts/{contract_id}/cancel")
    def cancel_contract(contract_id: int):
        try:
            return parking_store.cancel_contract(contract_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/parking/invoices")
    def list_invoices():
        return [parking_store.invoice(s["id"]) for s in parking_store.list_sessions() if s["ended_at"]]

    @app.get("/parking/invoices/{session_id}")
    def invoice(session_id: int):
        try:
            return parking_store.invoice(session_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/parking/contract-invoices")
    def contract_invoices():
        return parking_store.list_contract_invoices()

    @app.post("/parking/contracts/{contract_id}/invoice", status_code=201)
    def bill_contract(contract_id: int, request: ContractInvoiceRequest):
        try:
            return parking_store.bill_contract(contract_id, period=request.period)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/parking/contract-invoices/{invoice_id}/pay")
    def pay_contract_invoice(invoice_id: int, request: InvoicePaymentRequest):
        try:
            return parking_store.pay_contract_invoice(invoice_id, payment_method=request.payment_method)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/parking/sessions")
    def list_parking_sessions(active_only: bool = False) -> list[dict[str, object]]:
        return parking_store.list_sessions(active_only=active_only)

    @app.post("/parking/payments", status_code=201)
    def record_parking_payment(request: PaymentRequest) -> dict[str, object]:
        try:
            return parking_store.record_payment(**request.model_dump())
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/parking/reports/revenue")
    def parking_revenue_report(start_date: str | None = None, end_date: str | None = None) -> dict[str, object]:
        try:
            return parking_store.revenue_report(start_date=start_date, end_date=end_date)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/parking/dashboard")
    def parking_dashboard() -> dict[str, object]:
        return {
            "summary": parking_store.dashboard_summary(),
            "spots": parking_store.dashboard_spots(),
            "alerts": parking_store.list_alerts(unresolved_only=True),
            "revenue": parking_store.revenue_report(),
            "contracts": parking_store.list_contracts(),
            "sessions": parking_store.list_sessions(),
            "invoices": [parking_store.invoice(s["id"]) for s in parking_store.list_sessions() if s["ended_at"]],
            "contract_invoices": parking_store.list_contract_invoices(),
            "departures": parking_store.departure_reviews(),
        }

    @app.post("/parking/demo/seed")
    def seed_parking_demo() -> dict[str, object]:
        if not settings.enable_demo:
            raise HTTPException(403, "Demo endpoints are disabled")
        return {"spots": parking_store.seed_demo_data(), "summary": parking_store.dashboard_summary()}

    @app.post("/parking/demo/observe")
    def simulate_parking_observation(request: DemoObservationRequest) -> dict[str, object]:
        if not settings.enable_demo:
            raise HTTPException(403, "Demo endpoints are disabled")
        try:
            observed_at = datetime.fromisoformat(request.observed_at) if request.observed_at else None
            return parking_store.simulate_observation(request.spot_id, plate=request.plate, observed_at=observed_at)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/parking/spots/{spot_id}/checkout")
    def checkout_parking_spot(spot_id: str, ended_at: str | None = None) -> dict[str, object]:
        from datetime import datetime

        try:
            parsed_ended_at = datetime.fromisoformat(ended_at) if ended_at else None
            return parking_store.checkout(spot_id, ended_at=parsed_ended_at)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/parking/observe")
    def observe_parking(
        payload: Annotated[bytes, Body(media_type="application/octet-stream")],
        observed_at: str | None = None,
        camera_id: str | None = None,
    ) -> dict[str, object]:
        from datetime import datetime

        try:
            image = decode_image(payload, max_pixels=settings.max_image_pixels)
            result = provider.recognize(image)
            parsed_observed_at = datetime.fromisoformat(observed_at) if observed_at else None
            if camera_id:
                config = cameras.registry.get(camera_id)
                # Use the same normalized camera mapping for single-frame uploads.
                # Uploads are explicit observations, so they bypass temporal confirmation.
                observation = cameras.observe_upload(config, result, observed_at=parsed_observed_at)
            else:
                if cameras.registry.list():
                    raise ValueError("camera_id is required when cameras are configured")
                observation = parking_store.observe(result, observed_at=parsed_observed_at)
            return {"recognition": result.to_dict(), **observation}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, RuntimeError, ImportError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/runtime")
    def runtime_configuration():
        return {
            "demo_enabled": settings.enable_demo,
            "authentication_enabled": bool(settings.api_key),
            "camera_confirmations": settings.camera_confirmations,
            "camera_empty_confirmations": settings.camera_empty_confirmations,
            "vehicle_detection_configured": bool(settings.vehicle_weights and settings.vehicle_weights.is_file()),
            "ocr_confidence": settings.ocr_confidence,
            "enrichment_enabled": settings.enrichment_enabled,
            "reid_weights_found": settings.reid_weights.is_file(),
            "vlm_model": settings.vlm_model,
            "enrichment": intelligence.status(),
        }

    @app.get("/ready")
    def readiness():
        try:
            provider.get()
            parking_store.list_spots()
            return {"status": "ready", "models_loaded": True}
        except (FileNotFoundError, RuntimeError, ImportError, sqlite3.Error) as exc:
            raise HTTPException(503, "Models or database are not ready") from exc

    @app.get("/parking/vehicles/insights")
    def vehicle_insights(plate: str | None = None, limit: int = 100):
        try:
            return intelligence.list(plate=plate, limit=limit)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/parking/vehicles/analyze")
    def analyze_vehicle(payload: Annotated[bytes, Body(media_type="application/octet-stream")]):
        try:
            image = decode_image(payload, max_pixels=settings.max_image_pixels)
            return intelligence.analyze(image)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (RuntimeError, ImportError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/parking/observations")
    def observation_history(plate: str | None = None, limit: int = 100):
        try:
            return parking_store.observation_history(plate=plate, limit=limit)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/cameras")
    def list_cameras():
        return cameras.list()

    @app.post("/cameras", status_code=201)
    def save_camera(request: CameraRequest):
        try:
            source = request.source
            if source is None:
                source = cameras.registry.get(request.camera_id).source
            return cameras.save(
                CameraConfig(
                    request.camera_id,
                    request.name,
                    request.source_type,
                    source,
                    tuple(
                        CameraRegion(
                            r.spot_id,
                            tuple(r.bbox) if r.bbox is not None else None,
                            tuple(r.polygon) if r.polygon is not None else None,
                        )
                        for r in request.regions
                    ),
                    request.autostart,
                )
            )
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/cameras/{camera_id}/start")
    def start_camera(camera_id: str):
        try:
            return cameras.start(camera_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (FileNotFoundError, RuntimeError, ImportError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/cameras/{camera_id}/stop")
    def stop_camera(camera_id: str):
        try:
            return cameras.stop(camera_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/cameras/{camera_id}", status_code=204)
    def delete_camera(camera_id: str):
        try:
            cameras.delete(camera_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(status_code=204)

    @app.get("/cameras/{camera_id}/tracks")
    def camera_tracks(camera_id: str):
        try:
            return cameras.tracks(camera_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/cameras/{camera_id}/snapshot")
    def camera_snapshot(camera_id: str):
        try:
            jpeg = cameras.snapshot(camera_id)
            if jpeg is None:
                raise HTTPException(404, "No current camera frame")
            return Response(jpeg, media_type="image/jpeg")
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    return app


app = create_app()
