import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

import model


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "paf dataset"
ARTIFACTS_DIR = ROOT / "artifacts"
WEB_JOBS_DIR = ARTIFACTS_DIR / "web_jobs"
LOGS_DIR = WEB_JOBS_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PAF Endpoint Lab", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


class TrainRequest(BaseModel):
    run_name: str = Field(default="web_run", min_length=3, max_length=48)
    profile: str = Field(default="high_accuracy")
    epochs: int = Field(default=20, ge=1, le=200)
    batch_size: int = Field(default=16, ge=1, le=128)
    device: str = Field(default="auto")
    compile_model: bool = True
    no_filter: bool = False


class EvaluateRequest(BaseModel):
    checkpoint: str
    split: str = Field(default="test")


JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def read_log_tail(path: Path, max_lines: int = 120) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(lines[-max_lines:])


def serialise_job(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": job["id"],
        "kind": job["kind"],
        "command": job["command"],
        "status": job["status"],
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "ended_at": job["ended_at"],
        "return_code": job["return_code"],
        "log_path": str(job["log_path"]),
        "log_tail": read_log_tail(job["log_path"]),
    }


def update_job(job_id: str, **changes: Any) -> None:
    with JOBS_LOCK:
        JOBS[job_id].update(changes)


def watch_process(job_id: str, process: subprocess.Popen[str]) -> None:
    return_code = process.wait()
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job and job.get("log_handle"):
            job["log_handle"].close()
    update_job(
        job_id,
        status="completed" if return_code == 0 else "failed",
        ended_at=time.time(),
        return_code=return_code,
    )


def start_job(kind: str, command: List[str]) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    log_path = LOGS_DIR / f"{job_id}.log"
    log_handle = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    job = {
        "id": job_id,
        "kind": kind,
        "command": " ".join(command),
        "status": "running",
        "created_at": time.time(),
        "started_at": time.time(),
        "ended_at": None,
        "return_code": None,
        "log_path": log_path,
        "log_handle": log_handle,
        "process": process,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    threading.Thread(target=watch_process, args=(job_id, process), daemon=True).start()
    return serialise_job(job)


def stop_job(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        process = job["process"]
    if job["status"] != "running":
        return serialise_job(job)
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
    update_job(job_id, status="stopped", ended_at=time.time(), return_code=process.returncode)
    with JOBS_LOCK:
        return serialise_job(JOBS[job_id])


def detect_runtime() -> Dict[str, Any]:
    gpu_names: List[str] = []
    nvidia_ok = False
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        gpu_names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        nvidia_ok = bool(gpu_names)
    except Exception:
        gpu_names = []
    return {
        "gpu_detected": nvidia_ok,
        "gpu_names": gpu_names,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_device_count": torch.cuda.device_count(),
        "python": sys.version.split()[0],
    }


@lru_cache(maxsize=1)
def dataset_stats() -> Dict[str, Any]:
    records = model.load_records(DATA_DIR)
    lengths = [record.length for record in records]
    episodes = [len(record.af_intervals) for record in records]
    return {
        "records": len(records),
        "patients": len({record.patient_id for record in records}),
        "classes": dict(Counter(model.CLASS_NAMES[record.record_class] for record in records)),
        "length_min": min(lengths),
        "length_mean": round(sum(lengths) / len(lengths), 2),
        "length_median": sorted(lengths)[len(lengths) // 2],
        "length_max": max(lengths),
        "total_episodes": sum(episodes),
        "episode_mean": round(sum(episodes) / len(episodes), 3),
        "episode_max": max(episodes),
    }


def list_checkpoints() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for checkpoint in sorted(ARTIFACTS_DIR.rglob("*.pt")):
        stat = checkpoint.stat()
        items.append(
            {
                "name": checkpoint.stem,
                "path": str(checkpoint.relative_to(ROOT)),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified": stat.st_mtime,
            }
        )
    return items


def build_train_command(req: TrainRequest) -> List[str]:
    command = [
        sys.executable,
        "model.py",
        "--mode",
        "train",
        "--data-dir",
        str(DATA_DIR.relative_to(ROOT)),
        "--run-name",
        req.run_name,
        "--profile",
        req.profile,
        "--epochs",
        str(req.epochs),
        "--batch-size",
        str(req.batch_size),
        "--device",
        req.device,
    ]
    if req.compile_model:
        command.append("--compile-model")
    if req.no_filter:
        command.append("--no-filter")
    return command


def build_evaluate_command(req: EvaluateRequest) -> List[str]:
    return [
        sys.executable,
        "model.py",
        "--mode",
        "evaluate",
        "--checkpoint",
        req.checkpoint,
        "--split",
        req.split,
    ]


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"title": "PAF Endpoint Lab"},
    )


@app.get("/api/summary")
def summary() -> JSONResponse:
    with JOBS_LOCK:
        jobs = [serialise_job(job) for job in JOBS.values()]
    payload = {
        "runtime": detect_runtime(),
        "dataset": dataset_stats(),
        "checkpoints": list_checkpoints(),
        "jobs": sorted(jobs, key=lambda item: item["started_at"], reverse=True),
    }
    return JSONResponse(payload)


@app.post("/api/jobs/train")
def launch_train(req: TrainRequest) -> JSONResponse:
    return JSONResponse(start_job("train", build_train_command(req)))


@app.post("/api/jobs/evaluate")
def launch_evaluate(req: EvaluateRequest) -> JSONResponse:
    checkpoint = ROOT / req.checkpoint
    if not checkpoint.exists():
        raise HTTPException(status_code=404, detail="Checkpoint not found.")
    return JSONResponse(start_job("evaluate", build_evaluate_command(req)))


@app.get("/api/jobs")
def list_jobs() -> JSONResponse:
    with JOBS_LOCK:
        jobs = [serialise_job(job) for job in JOBS.values()]
    return JSONResponse(sorted(jobs, key=lambda item: item["started_at"], reverse=True))


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str) -> JSONResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return JSONResponse(serialise_job(job))


@app.post("/api/jobs/{job_id}/stop")
def job_stop(job_id: str) -> JSONResponse:
    return JSONResponse(stop_job(job_id))


def main() -> None:
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
