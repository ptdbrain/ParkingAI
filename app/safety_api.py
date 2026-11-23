"""Authenticated safety, parking advice and supervised layout proposal APIs."""

import hashlib
import json

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


class ZoneRequest(BaseModel):
    zone_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    camera_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=8)
    rules: list[str] = Field(min_length=1, max_length=7)
    direction: list[tuple[float, float]] | None = None
    durations: dict[str, float] = Field(default_factory=dict)
    enabled: bool = True


class ActionRequest(BaseModel):
    action: str
    reviewer: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)


class PreferenceRequest(BaseModel):
    access: str = "contract"
    vehicle_types: list[str] = Field(default_factory=lambda: ["car", "motorcycle", "bus", "truck"])
    locked: bool = False


class RecommendationRequest(BaseModel):
    plate: str = Field(default="", max_length=20)
    kind: str = "car"
    entry: tuple[float, float] = (0, 0)
    spot_id: str | None = None


class AcceptRequest(BaseModel):
    candidate_id: int = Field(ge=1)
    spot_id: str
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=8)
    confirmed: bool


def safety_router(cameras, safety, advice, decode):
    router = APIRouter(prefix="/parking")

    def media(table, key, id):
        with safety.store._connect() as c:
            row = c.execute(f"SELECT path,sha256 FROM {table} WHERE {key}=?", (id,)).fetchone()
        if not row:
            raise HTTPException(404, "Evidence image expired or unavailable")
        path = (safety.root / row[0]).resolve()
        if not path.is_relative_to(safety.root.resolve()) or not path.is_file():
            raise HTTPException(404, "Evidence image missing")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[1]:
            raise HTTPException(409, "Evidence image changed")
        return FileResponse(path)

    @router.get("/safety/zones")
    def zones(camera_id: str | None = None):
        return safety.zones(camera_id)

    @router.post("/safety/zones")
    def zone(payload: ZoneRequest):
        try:
            cameras.registry.get(payload.camera_id)
            if cameras.status(payload.camera_id)["state"] in {"running", "connecting", "reconnecting", "stopping"}:
                raise ValueError("Stop camera before changing safety rules")
            old = next((z for z in safety.zones() if z["zone_id"] == payload.zone_id), None)
            if old and old["camera_id"] != payload.camera_id:
                raise ValueError("Zone belongs to another camera")
            if payload.enabled and {"fire", "smoke"}.intersection(payload.rules):
                safety.worker.load()
            safety.save_zone(payload.model_dump())
            return payload.model_dump()
        except (ValueError, RuntimeError, ImportError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/safety/status")
    def status():
        return safety.status()

    @router.get("/safety/events")
    def events(camera_id: str | None = None, limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        return safety.events(camera_id, limit, offset)

    @router.get("/safety/events/{event_id}")
    def event(event_id: int):
        with safety.store._connect() as c:
            row = c.execute("SELECT * FROM safety_events WHERE id=?", (event_id,)).fetchone()
            actions = [
                dict(r) for r in c.execute("SELECT * FROM safety_actions WHERE event_id=? ORDER BY id", (event_id,))
            ]
        if row is None:
            raise HTTPException(404, "Event not found")
        return dict(row) | {"data": json.loads(row["data"]), "actions": actions}

    @router.post("/safety/events/{event_id}/action")
    def action(event_id: int, payload: ActionRequest):
        try:
            safety.action(event_id, payload.action, payload.reviewer, payload.note)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return event(event_id)

    @router.get("/safety/events/{event_id}/image")
    def image(event_id: int):
        return media("safety_images", "event_id", event_id)

    @router.get("/recommendations/preferences")
    def preferences():
        return advice.preferences()

    @router.put("/recommendations/preferences/{spot_id}")
    def preference(spot_id: str, payload: PreferenceRequest):
        try:
            advice.save_preferences(spot_id, payload.model_dump())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return payload.model_dump()

    @router.post("/recommendations")
    def recommendations(payload: RecommendationRequest):
        try:
            return advice.recommendations(payload.plate, payload.kind, payload.entry)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/recommendations/confirm")
    def confirm(payload: RecommendationRequest):
        result = recommendations(payload)
        if not payload.spot_id or not any(s["spot_id"] == payload.spot_id for s in result["choices"]):
            raise HTTPException(
                409, {"message": "Chỗ đỗ đã thay đổi hoặc không còn phù hợp", "recommendations": result}
            )
        return result | {"selected_spot_id": payload.spot_id}

    @router.post("/layout-proposals", status_code=202)
    def propose(camera_id: str, payload: bytes = Body(default=b"", media_type="application/octet-stream")):
        try:
            return advice.propose(
                camera_id, decode(payload, max_pixels=cameras.settings.max_image_pixels) if payload else None
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/layout-proposals/{job}")
    def proposal(job: str):
        try:
            return advice.proposal(job)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/layout-proposals/{job}/image")
    def reference(job: str):
        return media("layout_images", "proposal_id", job)

    @router.post("/layout-proposals/{job}/accept")
    def accept(job: str, payload: AcceptRequest):
        if not payload.confirmed:
            raise HTTPException(400, "Review and confirm the edited candidate first")
        try:
            return advice.accept(job, payload.candidate_id, payload.spot_id, payload.polygon)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    return router
