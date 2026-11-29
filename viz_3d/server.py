"""Local viewer for stereo-inertial trajectories and colored reconstructions.

    .venv/bin/python viz_3d/server.py
    open http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import zipfile
import sys
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import reconstruct as rec  # noqa: E402

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
app = FastAPI(title="TumTumSahur 6DOF viewer")


def _error_text(detail) -> str:
    if isinstance(detail, list):
        return "; ".join(item.get("msg", str(item)) if isinstance(item, dict) else str(item) for item in detail)
    return str(detail)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    text = _error_text(exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"detail": text, "error": text})
JOBS: dict[str, "Job"] = {}
BUSY = threading.Lock()


class Job:
    def __init__(self, sequence: str) -> None:
        self.lock = threading.Lock()
        self.state = {
            "id": uuid.uuid4().hex[:12],
            "sequence": sequence,
            "phase": "queued",
            "percent": 0.0,
            "message": "queued",
            "logs": [],
            "done": False,
            "error": None,
        }

    def update(self, phase: str, percent: float, message: str) -> None:
        with self.lock:
            self.state["phase"] = phase
            self.state["percent"] = round(float(percent), 1)
            self.state["message"] = message
            self.state["logs"].append(f"{phase}: {message}")
            self.state["logs"] = self.state["logs"][-180:]
            if phase == "done":
                self.state["done"] = True

    def fail(self, message: str) -> None:
        with self.lock:
            self.state["phase"] = "error"
            self.state["error"] = message
            self.state["done"] = True
            self.state["logs"].append(message)
            self.state["logs"] = self.state["logs"][-180:]

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.state))


def _start(job: Job, directory: Path, sequence_id: str, mode: str, method: str, max_frames: int | None) -> None:
    if not BUSY.acquire(blocking=False):
        job.fail("Another reconstruction is already running.")
        return

    def worker() -> None:
        try:
            rec.process_sequence(
                directory,
                sequence_id=sequence_id,
                mode=mode,
                method=method,
                max_frames=max_frames,
                force=mode == "rerun",
                progress=job.update,
            )
            job.update("done", 100, f"{sequence_id} ready")
        except Exception as error:  # noqa: BLE001 - surface the pipeline error in the UI
            job.fail(f"{error}\n{traceback.format_exc(limit=8)}")
        finally:
            BUSY.release()

    threading.Thread(target=worker, daemon=True).start()


def _require_name(sequence_id: str) -> str:
    if not NAME_RE.match(sequence_id):
        raise HTTPException(400, "Sequence name must be letters, numbers, _ or -.")
    return sequence_id


def _cache_file(sequence_id: str, name: str) -> Path:
    path = rec.cache_dir(_require_name(sequence_id)) / name
    if not path.is_file():
        raise HTTPException(404, f"{sequence_id} has no {name}. Build it first.")
    return path


@app.get("/api/sequences")
def sequences() -> dict:
    return {"data_root": str(rec.data_root()), "sequences": rec.list_sequences()}


@app.get("/api/sequence/{sequence_id}/data")
def sequence_data(sequence_id: str) -> FileResponse:
    return FileResponse(_cache_file(sequence_id, "scene.json"), media_type="application/json")


@app.get("/api/sequence/{sequence_id}/video")
def sequence_video(sequence_id: str) -> FileResponse:
    return FileResponse(_cache_file(sequence_id, "video.mp4"), media_type="video/mp4")


@app.get("/api/sequence/{sequence_id}/cloud")
def sequence_cloud(sequence_id: str) -> FileResponse:
    return FileResponse(_cache_file(sequence_id, "cloud.bin"), media_type="application/octet-stream")


@app.get("/api/sequence/{sequence_id}/tracks")
def sequence_tracks(sequence_id: str) -> FileResponse:
    return FileResponse(_cache_file(sequence_id, "tracks.bin"), media_type="application/octet-stream")


@app.get("/api/sequence/{sequence_id}/sanity")
def sequence_sanity(sequence_id: str) -> FileResponse:
    return FileResponse(_cache_file(sequence_id, "sanity_view.png"), media_type="image/png")


@app.post("/api/jobs")
async def create_job(body: dict) -> JSONResponse:
    mode = body.get("mode") or "cached"
    if mode not in ("cached", "rerun"):
        raise HTTPException(400, "mode must be cached or rerun")
    method = body.get("method") or "auto"
    max_frames = body.get("max_frames")
    if max_frames is not None:
        max_frames = int(max_frames)
        if max_frames < 4:
            raise HTTPException(400, "max_frames must be at least 4")
    if body.get("path"):
        directory = rec.find_sequence_root(Path(body["path"]))
        sequence_id = _require_name(body.get("name") or directory.name)
    else:
        sequence_id = _require_name(body.get("sequence") or "")
        directory = rec.sequence_directory(sequence_id)
        if directory is None:
            raise HTTPException(404, f"Unknown sequence {sequence_id}")
    job = Job(sequence_id)
    JOBS[job.state["id"]] = job
    _start(job, directory, sequence_id, mode, method, max_frames)
    return JSONResponse(job.snapshot())


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    mode: str = Form("rerun"),
    max_frames: str | None = Form(None),
) -> JSONResponse:
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(400, "Upload a .zip of the sequence folder.")
    rec.ensure_dirs()
    incoming = rec.UPLOADS / f"_incoming_{uuid.uuid4().hex}.zip"
    try:
        with incoming.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                output.write(chunk)
        extract_to = rec.UPLOADS / f"_zip_{uuid.uuid4().hex[:8]}"
        directory = rec.safe_extract_zip(incoming, extract_to)
        sequence_id = _require_name(name or directory.name)
        stored = rec.UPLOADS / sequence_id
        if stored.exists():
            shutil.rmtree(extract_to, ignore_errors=True)
            raise HTTPException(409, f"{sequence_id} already exists in uploads.")
        if directory.resolve() != stored.resolve():
            shutil.move(str(directory), str(stored))
        if extract_to.exists() and extract_to.resolve() != stored.resolve():
            shutil.rmtree(extract_to, ignore_errors=True)
        limit = int(max_frames) if max_frames else None
        job = Job(sequence_id)
        JOBS[job.state["id"]] = job
        _start(job, stored, sequence_id, mode if mode in ("cached", "rerun") else "rerun", "auto", limit)
        return JSONResponse(job.snapshot())
    except HTTPException:
        raise
    except (zipfile.BadZipFile, ValueError, FileNotFoundError) as error:
        raise HTTPException(400, str(error)) from error
    finally:
        incoming.unlink(missing_ok=True)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return job.snapshot()


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")

    async def stream():
        previous = ""
        while True:
            snap = job.snapshot()
            payload = json.dumps(snap)
            if payload != previous:
                yield f"data: {payload}\n\n"
                previous = payload
            if snap["done"]:
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


class FreshStatic(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if path.endswith((".js", ".css", ".html")):
            response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", FreshStatic(directory=ROOT / "static"), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the 6DOF reconstruction viewer.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    rec.ensure_dirs()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
