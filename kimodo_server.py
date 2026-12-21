from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time as _time
import uuid
from typing import Optional

import pathlib
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

log = logging.getLogger("kimodo_server")
logging.basicConfig(level=logging.INFO)

OUTPUT_DIR = pathlib.Path(os.environ.get("OUTPUT_DIR", "/workspace/output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEV_REFERENCE = OUTPUT_DIR / "dev_reference.npz"
MOCK_MODE = os.environ.get("MOCK_MODE", "1") == "1"

# Which motion model package this server runs: "kimodo" or "ardy". The two have
# separate Python dependencies, so each backend runs as its own server process.
BACKEND = os.environ.get("BACKEND", "kimodo")
if BACKEND not in ("kimodo", "ardy"):
    raise ValueError(f"BACKEND must be 'kimodo' or 'ardy', got {BACKEND!r}")

# Length limits. Kimodo documents 10 s per prompt; ARDY generates in chunks over a
# sliding history, so one prompt can run longer. The whole clip is capped at 30 s,
# the longest tested.
MAX_SEGMENT = {"kimodo": 10.0, "ardy": 30.0}[BACKEND]
MAX_TOTAL = 30.0

# Model to preload at startup; empty falls back to the backend's default model.
RESIDENT_MODEL = os.environ.get("RESIDENT_MODEL", "")

_jobs: dict[str, dict] = {}

# Resident-mode state: a single-slot model cache and a lock that serialises
# inference (one GPU → one generation at a time).
_model = None
_model_key: Optional[str] = None
_model_lock = asyncio.Lock()


def _ensure_model(name: str):
    """Load (or reuse) the resident model. The cache key is the resolved canonical
    model name, so aliases (e.g. an empty preload default and the HDA's
    "Kimodo-SOMA-RP-v1.2") map to the same key and reuse the loaded model instead
    of reloading. Single slot: a different model replaces the previous one to
    bound VRAM to one model at a time."""
    global _model, _model_key
    import torch

    if BACKEND == "ardy":
        from ardy.model import load_model
        from ardy.model.registry import resolve_model_name
        key = resolve_model_name(name or "soma")
    else:
        from kimodo import load_model
        from kimodo.model.registry import resolve_model_name
        key = resolve_model_name(name or "", default_family="Kimodo")
    if _model is not None and _model_key == key:
        return _model
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log.info("[RESIDENT] loading %s model %s on %s ...", BACKEND, key, device)
    if BACKEND == "ardy":
        model = load_model(key, device=device)
    else:
        model = load_model(key, device=device, default_family="Kimodo")
    _model, _model_key = model, key
    log.info("[RESIDENT] model ready: %s", key)
    return model


def _build_constraints(constraints, model) -> list:
    """Turn the request's constraint dicts into the backend's constraint objects.
    Kimodo and ARDY share the constraint dict format and constructor order.

    Standard Kimodo dicts (root2d / fullbody / end-effector with local axis-angle)
    go through load_constraints_lst. The bridge also accepts two "global" dict types
    authored from posed Houdini geometry — `fullbody-global` and `ee-global` — which
    carry global joint positions + rotation matrices and are built via the constraint
    constructors directly (the path Kimodo's own demo uses), avoiding any local /
    rest-pose convention round-trip on the client side."""
    if not constraints:
        return []
    import torch
    if BACKEND == "ardy":
        from ardy.constraints import (
            load_constraints_lst, FullBodyConstraintSet, EndEffectorConstraintSet,
        )
    else:
        from kimodo.constraints import (
            load_constraints_lst, FullBodyConstraintSet, EndEffectorConstraintSet,
        )
    skeleton = model.skeleton
    device = skeleton.device
    # The HDA sends SOMA77 (77-joint) global data, but a SOMA-RP model constrains on
    # its smaller model skeleton (e.g. SOMASkeleton30). Map 77 -> the model joint set/
    # order the same way Kimodo's demo does (get_skel_slice against the 77 skeleton).
    src77 = getattr(skeleton, "somaskel77", None)
    skel_slice = (
        skeleton.get_skel_slice(src77)
        if src77 is not None and getattr(src77, "nbjoints", None) != skeleton.nbjoints
        else None
    )
    std, extra = [], []
    for c in constraints:
        t = c.get("type")
        if t in ("fullbody-global", "ee-global"):
            pos = torch.tensor(c["global_joints_positions"], dtype=torch.float32, device=device)
            rot = torch.tensor(c["global_joints_rots"], dtype=torch.float32, device=device)
            if skel_slice is not None and pos.shape[1] != skeleton.nbjoints:
                pos, rot = pos[:, skel_slice], rot[:, skel_slice]
            fi = torch.tensor(c["frame_indices"])
            sr = c.get("smooth_root_2d")
            sr = torch.tensor(sr, dtype=torch.float32, device=device) if sr else None
            # The 5th argument is the root 2D path (`smooth_root_2d` in Kimodo,
            # `root_2d` in ARDY), so pass it by position.
            if t == "fullbody-global":
                extra.append(FullBodyConstraintSet(skeleton, fi, pos, rot, sr))
            else:
                extra.append(EndEffectorConstraintSet(
                    skeleton, fi, pos, rot, sr, joint_names=c["joint_names"]))
        else:
            std.append(c)
    return (load_constraints_lst(std, skeleton) if std else []) + extra


def _infer_resident(req: "GenerateRequest", out_path: pathlib.Path) -> None:
    """Blocking in-process inference on the configured backend."""
    if BACKEND == "ardy":
        _infer_ardy(req, out_path)
    else:
        _infer_kimodo(req, out_path)


def _infer_kimodo(req: "GenerateRequest", out_path: pathlib.Path) -> None:
    """Mirrors kimodo/scripts/generate.py main()."""
    from kimodo.exports.motion_io import save_kimodo_npz

    model = _ensure_model(req.model)
    timeline = _timeline(req)
    texts = [p for p, _ in timeline]
    num_frames = [int(float(d) * model.fps) for _, d in timeline]
    constraint_lst = _build_constraints(req.constraints, model)

    # Multi-prompt mode crops every constraint to each segment, and Kimodo at
    # e1c219c crashes on a crop with no frames left (nv-tlabs/kimodo#57). An empty
    # constraint adds nothing, so drop those before Kimodo builds the conditions.
    # Remove this once that issue is fixed upstream (tracked in this repo's issue #18).
    motion_rep = model.motion_rep
    build_conditions = motion_rep.create_conditions_from_constraints_batched

    def build_conditions_without_empty(constraints_lst, *args, **kwargs):
        if constraints_lst and not isinstance(constraints_lst[0], list):
            constraints_lst = [c for c in constraints_lst if len(c.frame_indices) > 0]
        return build_conditions(constraints_lst, *args, **kwargs)

    motion_rep.create_conditions_from_constraints_batched = build_conditions_without_empty
    try:
        output = model(
            texts,
            num_frames,
            num_denoising_steps=100,
            num_samples=1,
            multi_prompt=True,
            num_transition_frames=5,
            post_processing=True,
            constraint_lst=constraint_lst,
            return_numpy=True,
        )
    finally:
        del motion_rep.create_conditions_from_constraints_batched   # back to the class method
    n = int(output["posed_joints"].shape[0])
    single = {
        k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == n else v)
        for k, v in output.items()
    }
    save_kimodo_npz(str(out_path), single)


def _infer_ardy(req: "GenerateRequest", out_path: pathlib.Path) -> None:
    """Mirrors ardy/scripts/generate.py main() with its defaults, for one sample."""
    import torch
    from ardy.motion_rep.tools import length_to_mask
    from ardy.postprocess import post_process_motion
    from ardy.skeleton import SOMASkeleton30
    from ardy.tools import to_numpy

    model = _ensure_model(req.model)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    fps = model.motion_rep.fps
    timeline = _timeline(req)
    seg_frames = [int(float(d) * fps) for _, d in timeline]
    num_frames = sum(seg_frames)
    # Same history budget as generate.py: the trained window is 10 s, so each
    # autoregressive step sees at most 10 s minus the generation horizon.
    patch = model.num_frames_per_token
    window = (int(10 * fps) // patch) * patch
    history_frames = ((window - model.gen_horizon_len) // patch) * patch

    constraint_lst = _build_constraints(req.constraints, model)
    lengths = torch.tensor([num_frames], device=device)
    observed_motion, motion_mask = None, None
    if constraint_lst:
        observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
            constraint_lst, lengths, to_normalize=True, device=device,
        )
    # ARDY generates one gen_horizon_len window at a time with a single text
    # embedding. For a timeline, encode every prompt once and give each window the
    # prompt whose segment holds the window's middle frame. This wraps ARDY's private
    # _generate_window, so it depends on that method's signature.
    texts = [p for p, _ in timeline]
    text_feat, text_pad_mask = model._encode_text(texts)
    seg_ends = np.cumsum(seg_frames)
    generate_window = model._generate_window

    def window_with_segment_prompt(history_sequence, global_transl, history_start_frame,
                                   history_end_frame, total_frames, _text_feat, _text_pad_mask,
                                   *args, **kwargs):
        mid = history_end_frame + model.gen_horizon_len // 2
        i = min(int(np.searchsorted(seg_ends, mid, side="right")), len(texts) - 1)
        return generate_window(history_sequence, global_transl, history_start_frame,
                               history_end_frame, total_frames, text_feat[i:i + 1],
                               text_pad_mask[i:i + 1], *args, **kwargs)

    model._generate_window = window_with_segment_prompt
    try:
        with torch.no_grad():
            motion = model(
                texts[:1],
                num_frames,
                num_denoising_steps=int(model.diffusion.num_base_steps),
                pad_mask=length_to_mask(lengths),
                first_heading_angle=torch.zeros(1, device=device),  # facing +Z
                motion_mask=motion_mask,
                observed_motion=observed_motion,
                cfg_weight=(2.0, 2.0),
                text_feat=text_feat[:1],
                text_pad_mask=text_pad_mask[:1],
                crop_history_length=history_frames,
            )
            output = model.motion_rep.inverse(motion, is_normalized=True)
    finally:
        del model._generate_window   # back to the class method
    output.update(post_process_motion(
        output["local_rot_mats"], output["root_positions"], output["foot_contacts"],
        model.skeleton, constraint_lst=constraint_lst or None,
    ))
    if isinstance(model.skeleton, SOMASkeleton30):
        output = model.skeleton.output_to_SOMASkeleton77(output)
    output = to_numpy(output)
    single = {
        k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == 1 else v)
        for k, v in output.items()
    }
    np.savez(str(out_path), fps=np.asarray(fps), **single)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MOCK_MODE:
        # Preload the model now so the first /generate skips the load.
        await asyncio.to_thread(_ensure_model, RESIDENT_MODEL)
    yield


app = FastAPI(title=f"Motion API ({BACKEND})", lifespan=lifespan)


class Segment(BaseModel):
    prompt: str
    duration: float


class GenerateRequest(BaseModel):
    prompt: str
    duration: float = 3.0
    model: str = "soma-rp"
    num_samples: int = 1
    force: bool = False          # bypass the cache and re-run inference
    constraints: Optional[list] = None   # Kimodo constraint dicts (type/frame_indices/...)
    # Prompt timeline: when given, these segments play in order and replace
    # prompt/duration. Constraint frame indices count over the whole timeline.
    segments: Optional[list[Segment]] = None


def _timeline(req: GenerateRequest) -> list[tuple[str, float]]:
    if req.segments:
        return [(s.prompt, s.duration) for s in req.segments]
    return [(req.prompt, req.duration)]


class JobStatus(BaseModel):
    job_id: str
    status: str          # queued | running | done | failed | cancelled
    npz_path: Optional[str] = None
    prompt: Optional[str] = None
    frames: Optional[int] = None
    joints: Optional[int] = None
    error: Optional[str] = None
    elapsed: Optional[float] = None
    cached: Optional[bool] = None    # True if served from a cached NPZ


def _cache_key(prompt: str, duration: float, model: str, constraints=None, segments=None) -> str:
    key = {"prompt": prompt, "duration": duration, "model": model, "constraints": constraints}
    if segments:   # only timeline requests carry it, so single-prompt keys are unchanged
        key["segments"] = segments
    payload = json.dumps(key, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mock_mode": MOCK_MODE, "backend": BACKEND}


@app.get("/jobs/{job_id}/download")
def download_job(job_id: str) -> FileResponse:
    """Serve a finished job's NPZ over HTTP (used by the remote HDA, since a
    remote Houdini cannot read the server's filesystem via a path rewrite)."""
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found.")
    npz = _jobs[job_id].get("npz_path")
    if not npz:
        raise HTTPException(409, f"Job {job_id} has no output (status={_jobs[job_id]['status']}).")
    path = pathlib.Path(npz).resolve()
    if not path.is_relative_to(OUTPUT_DIR.resolve()):
        raise HTTPException(403, "Output path is outside the output directory.")
    if not path.exists():
        raise HTTPException(404, "Output file is missing.")
    return FileResponse(str(path), media_type="application/octet-stream", filename=path.name)


@app.post("/generate", status_code=202)
async def generate(req: GenerateRequest) -> JobStatus:
    durations = [d for _, d in _timeline(req)]
    if not all(0 < d <= MAX_SEGMENT for d in durations):
        raise HTTPException(422, f"each prompt's duration must be in (0, {MAX_SEGMENT:g}] s for the {BACKEND} backend.")
    if sum(durations) > MAX_TOTAL:
        raise HTTPException(422, f"total duration must be at most {MAX_TOTAL:g} s.")
    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"status": "queued", "started_at": _time.monotonic(), "prompt": req.prompt}
    asyncio.create_task(_run_job(job_id, req))
    log.info("[JOB] %s queued — prompt='%s'", job_id[:8], req.prompt)
    return JobStatus(job_id=job_id, status="queued", prompt=req.prompt)


@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> JobStatus:
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found.")
    job = _jobs[job_id]
    elapsed = job.get("elapsed")
    if elapsed is None and "started_at" in job:
        elapsed = _time.monotonic() - job["started_at"]
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        npz_path=job.get("npz_path"),
        prompt=job.get("prompt"),
        frames=job.get("frames"),
        joints=job.get("joints"),
        error=job.get("error"),
        elapsed=round(elapsed, 1) if elapsed is not None else None,
        cached=job.get("cached"),
    )


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> JobStatus:
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found.")
    job = _jobs[job_id]
    if job["status"] not in ("queued", "running"):
        return job_status(job_id)
    # In-process inference can't be hard-interrupted: mark cancelled so a queued
    # job is skipped and a finished result is discarded.
    job["status"] = "cancelled"
    job["elapsed"] = round(_time.monotonic() - job.get("started_at", _time.monotonic()), 1)
    log.info("[CANCEL] %s", job_id[:8])
    return job_status(job_id)


async def _run_job(job_id: str, req: GenerateRequest) -> None:
    job = _jobs[job_id]
    if job.get("status") == "cancelled":  # cancelled while still queued
        job["elapsed"] = round(_time.monotonic() - job["started_at"], 1)
        return
    job["status"] = "running"

    try:
        if MOCK_MODE:
            if not DEV_REFERENCE.exists():
                job.update(status="failed", error=f"dev_reference.npz not found at {DEV_REFERENCE}")
                return
            log.info("[MOCK] %s → %s", job_id[:8], DEV_REFERENCE)
            data = np.load(DEV_REFERENCE)
            T, J = data["posed_joints"].shape[:2]
            job.update(status="done", npz_path=str(DEV_REFERENCE), frames=T, joints=J,
                       elapsed=round(_time.monotonic() - job["started_at"], 1))
            return

        segments = [s.model_dump() for s in req.segments] if req.segments else None
        out_path = OUTPUT_DIR / f"{_cache_key(req.prompt, req.duration, req.model, req.constraints, segments)}.npz"

        if not req.force and out_path.exists():
            data = np.load(out_path)
            T, J = data["posed_joints"].shape[:2]
            log.info("[CACHE] %s → %s", job_id[:8], out_path.name)
            job.update(status="done", npz_path=str(out_path), frames=T, joints=J,
                       cached=True, elapsed=round(_time.monotonic() - job["started_at"], 1))
            return

        # In-process inference, serialised on the single GPU. Cannot be hard-
        # cancelled mid-run; a cancel marks the job and the result is discarded.
        async with _model_lock:
            if job.get("status") == "cancelled":
                job["elapsed"] = round(_time.monotonic() - job["started_at"], 1)
                return
            log.info("[GEN] %s prompt=%r", job_id[:8], req.prompt)
            await asyncio.to_thread(_infer_resident, req, out_path)
        if job.get("status") == "cancelled":  # cancelled while inference ran
            job["elapsed"] = round(_time.monotonic() - job["started_at"], 1)
            return

        elapsed = round(_time.monotonic() - job["started_at"], 1)
        if not out_path.exists():
            job.update(status="failed", error="Output file not found after inference.", elapsed=elapsed)
            return

        data = np.load(out_path)
        T, J = data["posed_joints"].shape[:2]
        out_path.with_suffix(".json").write_text(json.dumps({
            "prompt": req.prompt, "duration": req.duration, "model": req.model, "segments": segments,
            "frames": int(T), "joints": int(J), "created": _time.time(),
        }, indent=2))
        log.info("[DONE] %s — %d frames, %d joints, %.1fs", job_id[:8], T, J, elapsed)
        job.update(status="done", npz_path=str(out_path), frames=T, joints=J,
                   cached=False, elapsed=elapsed)
    except Exception as exc:  # never leave a job stuck in "running"
        if job.get("status") != "cancelled":
            log.exception("[FAIL] %s", job_id[:8])
            job.update(status="failed", error=str(exc)[-500:],
                       elapsed=round(_time.monotonic() - job["started_at"], 1))
