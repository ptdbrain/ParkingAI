"""Export vehicle IDs and trajectories from a local video, without parking ROIs or OCR."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.detector import UltralyticsVehicleDetector  # noqa: E402
from app.tracking import VehicleTracker, draw_tracks  # noqa: E402


def track_video(
    source: Path, output: Path, detector, settings: Settings, *, every_nth: int = 1, max_frames: int = 0,
) -> dict:
    """Write sampled-frame MP4 and JSONL; timestamps follow video frames, not CPU time."""
    if every_nth < 1 or max_frames < 0:
        raise ValueError("every_nth must be positive and max_frames non-negative")
    if not source.is_file():
        raise ValueError("Source video does not exist")
    capture = cv2.VideoCapture(str(source))
    writer = None
    started = time.monotonic()
    tracker = VehicleTracker(
        max_age=settings.tracking_max_age, trail_points=settings.tracking_trail_points,
        min_hits=settings.tracking_min_hits,
    )
    decoded = processed = 0
    size = None
    try:
        if not capture.isOpened():
            raise ValueError("Unable to open source video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fallback = not math.isfinite(fps) or fps <= 0
        fps = 25.0 if fallback else fps
        output.mkdir(parents=True, exist_ok=False)
        with (output / "tracks.jsonl").open("x", encoding="utf-8") as records:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index = decoded
                decoded += 1
                if frame_index % every_nth:
                    continue
                height, width = frame.shape[:2]
                if width * height > settings.max_image_pixels:
                    raise ValueError("Video frame exceeds ANPR_MAX_IMAGE_PIXELS")
                if size is None:
                    size = width, height
                    writer = cv2.VideoWriter(str(output / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / every_nth, size)
                    if not writer.isOpened():
                        raise RuntimeError("Unable to create annotated video")
                elif size != (width, height):
                    raise ValueError("Video resolution changed; output video requires a fixed resolution")
                snapshot = tracker.update(
                    detector.detect(frame), timestamp=frame_index / fps, width=width, height=height,
                )
                # Archive every observation, rather than repeating bounded history in every line.
                records.write(json.dumps({
                    "frame_index": frame_index,
                    **{key: value for key, value in snapshot.items() if key != "recent_tracks"},
                }) + "\n")
                draw_tracks(frame, snapshot)
                writer.write(frame)
                processed += 1
                if max_frames and processed >= max_frames:
                    break
        if not processed:
            raise ValueError("Video contains no readable frames")
        tracker.finish("frame_limit" if max_frames and processed >= max_frames else "end_of_video")
        summary = {
            "status": "complete", "processed_frames": processed, "decoded_frames": decoded,
            "source_fps": fps, "fps_fallback_used": fallback, "every_nth": every_nth,
            "wall_seconds": round(time.monotonic() - started, 3),
            "tracker": tracker.snapshot(),
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing paths are refused")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--every-nth", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes the full video")
    args = parser.parse_args()
    try:
        if args.env_file:
            from dotenv import load_dotenv

            if not args.env_file.is_file():
                raise ValueError("Environment file does not exist")
            load_dotenv(args.env_file, override=True)
        settings = Settings.from_env()
        weights = args.weights or settings.vehicle_weights
        if weights is None:
            raise ValueError("Configure VEHICLE_DETECTOR_WEIGHTS or supply --weights")
        detector = UltralyticsVehicleDetector(
            weights, confidence_threshold=settings.vehicle_confidence,
            image_size=settings.detector_image_size, device=args.device or settings.device,
        )
        result = track_video(
            args.source, args.output, detector, settings, every_nth=args.every_nth, max_frames=args.max_frames,
        )
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({key: value for key, value in result.items() if key != "tracker"}, indent=2))
    print(f"total_tracks={result['tracker']['total_created']} output={args.output}")


if __name__ == "__main__":
    main()
