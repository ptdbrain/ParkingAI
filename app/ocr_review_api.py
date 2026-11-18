"""Authenticated routes for the local OCR review workspace."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.ocr_review import OCRReviewStore, ReviewConflict, export_csv


class ReviewLabelRequest(BaseModel):
    status: Literal["reviewed", "unreadable", "pending"]
    text: str | None = Field(default=None, max_length=32)
    reviewed_by: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)
    revision: int = Field(ge=0, strict=True)
    confirmed: bool = Field(default=False, strict=True)


def mount_review_routes(app: FastAPI, review: OCRReviewStore) -> None:
    def require_sample(sample_id: str) -> dict:
        try:
            return review.get(sample_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/parking/ocr/summary")
    def review_summary():
        return review.summary()

    @app.get("/parking/ocr/samples")
    def review_samples(split: str = "test", status: str = "pending", limit: int = 50, offset: int = 0):
        try:
            return review.list(split=split, status=status, limit=limit, offset=offset)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/parking/ocr/samples/{sample_id}")
    def review_sample(sample_id: str):
        return require_sample(sample_id)

    @app.get("/parking/ocr/samples/{sample_id}/image")
    def review_image(sample_id: str, view: Literal["crop", "original"] = "crop"):
        require_sample(sample_id)
        try:
            path = review.image_path(sample_id, view)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.put("/parking/ocr/samples/{sample_id}/label")
    def review_label(sample_id: str, payload: ReviewLabelRequest):
        require_sample(sample_id)
        if not payload.confirmed:
            raise HTTPException(400, "Confirm that you inspected the image before saving a label")
        try:
            return review.label(sample_id, **payload.model_dump(exclude={"confirmed"}))
        except ReviewConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/parking/ocr/samples/{sample_id}/history")
    def review_history(sample_id: str):
        require_sample(sample_id)
        return review.history(sample_id)

    @app.get("/parking/ocr/export")
    def review_export(split: Literal["train", "validation", "test"] = "test", format: Literal["json", "csv"] = "json"):
        snapshot = review.export(split)
        body = export_csv(snapshot) if format == "csv" else json.dumps(snapshot, ensure_ascii=False, indent=2)
        return Response(
            body,
            media_type="text/csv" if format == "csv" else "application/json",
            headers={
                "Content-Disposition": f'attachment; filename="ocr-{split}.{format}"',
                "Cache-Control": "no-store",
            },
        )
