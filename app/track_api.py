"""Authenticated archive browsing and source-verified file replay."""

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.track_archive import fingerprint


def tracking_router(cameras, intelligence):
    router = APIRouter(prefix="/tracking")
    archive = cameras.archive

    @router.get("/runs")
    def runs(
        camera_id: str | None = None,
        limit: int = Query(50, ge=1, le=100),
        offset: int = Query(0, ge=0),
        since: str | None = None,
        until: str | None = None,
        plate: str | None = None,
    ):
        return archive.runs(camera_id or None, limit, offset, since, until, plate)

    @router.get("/runs/{session}")
    def run(session: str):
        try:
            result = archive.run(session)
            result.pop("source", None)
            return result
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/runs/{session}/tracks")
    def tracks(session: str, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
        try:
            return archive.tracks(session, limit, offset)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/runs/{session}/tracks/{track}")
    def track_detail(session: str, track: int):
        with archive.store._connect() as c:
            row = c.execute(
                "SELECT data FROM tracking_tracks WHERE session_id=? AND track_id=?", (session, track)
            ).fetchone()
        if row is None:
            raise HTTPException(404, "Track not found")
        import json

        return json.loads(row[0])

    @router.get("/runs/{session}/tracks/{track}/points")
    def points(session: str, track: int, offset: int = Query(0, ge=0), limit: int = Query(1000, ge=1, le=5000)):
        try:
            return archive.points(session, track, offset, limit)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/runs/{session}/tracks/{track}/image")
    def image(session: str, track: int):
        try:
            return FileResponse(archive.image(session, track), media_type="image/jpeg")
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/runs/{session}/tracks/{track}/insights")
    def insights(session: str, track: int):
        with archive.store._connect() as c:
            rows = c.execute(
                "SELECT * FROM vehicle_insights WHERE spot_id=? ORDER BY id DESC LIMIT 10",
                (f"track:{session}:{track}",),
            ).fetchall()
        return [intelligence._public(row) for row in rows]

    @router.get("/runs/{session}/video")
    def video(session: str):
        try:
            source = archive.run(session)
            if source["source_type"] != "file":
                raise HTTPException(409, "Live source was not recorded; trajectories and images remain available")
            path = cameras.registry.file_path(source["source"])
            if fingerprint(path) != source["source_sha"]:
                raise HTTPException(409, "Source video changed; restore the original file to replay")
            return FileResponse(path)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    return router
