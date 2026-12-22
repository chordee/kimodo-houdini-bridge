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

# Length limits: Kimodo documents 10 s per prompt, and a prompt timeline is capped
# at 30 s, the longest tested.
MAX_SEGMENT = 10.0
MAX_TOTAL = 30.0

# Model to preload at startup; empty falls back to kimodo.DEFAULT_MODEL.
RESIDENT_MODEL = os.environ.get("KIMODO_MODEL", "")

_jobs: dict[str, dict] = {}

# Resident-mode state: a single-slot model cache and a lock that serialises
# inference (one GPU → one generation at a time).
_model = None
_model_key: Optional[str] = None
_model_lock = asyncio.Lock()


def _ensure_model(name: str):
    """Load (or reuse) the resident Kimodo model. The cache key is the resolved
    canonical model name, so aliases (e.g. an empty preload default and the HDA's
    "Kimodo-SOMA-RP-v1.2") map to the same key and reuse the loaded model instead
    of reloading. Single slot: a different model replaces the previous one to
    bound VRAM to one model at a time."""
    global _model, _model_key
    import torch
    from kimodo import load_model
    from kimodo.model.registry import resolve_model_name

    key = resolve_model_name(name or "", default_family="Kimodo")
    if _model is not None and _model_key == key:
        return _model
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log.info("[RESIDENT] loading model %s on %s ...", key, device)
    model, resolved = load_model(
        key, device=device, default_family="Kimodo", return_resolved_name=True
    )
    _model, _model_key = model, key
    log.info("[RESIDENT] model ready: %s", resolved)
    return model


def _build_constraints(constraints, model) -> list:
    """Turn the request's constraint dicts into Kimodo constraint objects.

    Standard Kimodo dicts (root2d / fullbody / end-effector with local axis-angle)
    go through load_constraints_lst. The bridge also accepts two "global" dict types
    authored from posed Houdini geometry — `fullbody-global` and `ee-global` — which
    carry global joint positions + rotation matrices and are built via the constraint
    constructors directly (the path Kimodo's own demo uses), avoiding any local /
    rest-pose convention round-trip on the client side."""
    if not constraints:
        return []
    import torch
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
            if t == "fullbody-global":
                extra.append(FullBodyConstraintSet(skeleton, fi, pos, rot, smooth_root_2d=sr))
            else:
                extra.append(EndEffectorConstraintSet(
                    skeleton, fi, pos, rot, sr, joint_names=c["joint_names"]))
        else:
            std.append(c)
    return (load_constraints_lst(std, skeleton) if std else []) + extra


# Frames Kimodo's multi-prompt mode pins at the start of each new segment.
KIMODO_TRANSITION_FRAMES = 5
# Shortest first prompt Kimodo handles: its root-path smoothing fails on 3 frames.
KIMODO_MIN_FIRST_FRAMES = 5


def _kimodo_continue_constraints(req: "GenerateRequest", prefix: dict, model):
    """Constraints and start pose for continuing `prefix` with Kimodo.

    Kimodo has no history input. Its multi-prompt mode joins segments by pinning
    the first frames of the next segment to the last frames of the previous one,
    with the root moved to the origin and the start heading taken from those
    frames. Do the same: the new clip opens on the last KIMODO_TRANSITION_FRAMES
    kept frames, and the requested constraints are moved into the new clip's
    frames and space. Returns (constraint dicts, start heading, root offset, frames
    the new clip shares with the kept ones).
    """
    import torch
    from kimodo.motion_rep.feature_utils import compute_heading_angle

    keep = len(prefix["root_positions"])
    k = min(KIMODO_TRANSITION_FRAMES, keep)
    t0 = keep - k                                   # result frame of the new clip's frame 0
    smooth = prefix.get("smooth_root_pos", prefix["root_positions"])[:, [0, 2]]
    r0 = smooth[t0].astype(np.float64)
    skel77 = getattr(model.skeleton, "somaskel77", model.skeleton)
    pj = torch.tensor(prefix["posed_joints"][None, t0:t0 + 1], dtype=torch.float32)
    heading = float(compute_heading_angle(pj, skel77)[0, 0])

    def moved_positions(pos):
        pos = np.array(pos, dtype=np.float64)
        pos[..., 0] -= r0[0]
        pos[..., 2] -= r0[1]
        return pos.tolist()

    out = []
    for c in req.constraints or []:
        t = c.get("type")
        if t not in ("root2d", "fullbody-global", "ee-global"):
            raise ValueError(f"Continuing with Kimodo supports root2d, fullbody-global and ee-global "
                             f"constraints, not {t!r}.")
        frames = [f for f in c["frame_indices"] if f >= keep]   # the kept frames are not constrained
        if not frames:
            continue
        pick = [i for i, f in enumerate(c["frame_indices"]) if f >= keep]
        c2 = dict(c, frame_indices=[f - t0 for f in frames])
        if c.get("smooth_root_2d"):
            c2["smooth_root_2d"] = (np.array(c["smooth_root_2d"], dtype=np.float64)[pick] - r0).tolist()
        if c.get("global_root_heading") is not None:
            c2["global_root_heading"] = np.array(c["global_root_heading"])[pick].tolist()
        if t != "root2d":
            c2["global_joints_positions"] = moved_positions(np.array(c["global_joints_positions"])[pick])
            c2["global_joints_rots"] = np.array(c["global_joints_rots"])[pick].tolist()
        out.append(c2)

    pin = {
        "frame_indices": list(range(k)),
        "global_joints_positions": moved_positions(prefix["posed_joints"][t0:keep]),
        "global_joints_rots": prefix["global_rot_mats"][t0:keep].tolist(),
        "smooth_root_2d": (smooth[t0:keep] - r0).tolist(),
    }
    out.append(dict(pin, type="fullbody-global"))
    # A separate end-effector set keeps hand and foot rotations, as Kimodo does.
    out.append(dict(pin, type="ee-global", joint_names=["LeftHand", "RightHand", "LeftFoot", "RightFoot"]))
    return out, heading, r0, k


def _infer_resident(req: "GenerateRequest", out_path: pathlib.Path) -> None:
    """Blocking in-process inference. Mirrors kimodo/scripts/generate.py main().
    With continue_npz, the new clip opens on the kept frames (see
    _kimodo_continue_constraints)."""
    import torch
    from kimodo.exports.motion_io import save_kimodo_npz

    model = _ensure_model(req.model)
    timeline = _timeline(req)
    texts = [p for p, _ in timeline]
    num_frames = [_frame_count(d, model.fps) for _, d in timeline]
    prefix = _load_continue_npz(req)
    heading, r0, shared = None, None, 0
    constraints = req.constraints
    if prefix:
        constraints, heading, r0, shared = _kimodo_continue_constraints(req, prefix, model)
        num_frames[0] += shared
    constraint_lst = _build_constraints(constraints, model)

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
            first_heading_angle=None if heading is None else torch.tensor([heading]),
            return_numpy=True,
        )
    finally:
        del motion_rep.create_conditions_from_constraints_batched   # back to the class method
    n = int(output["posed_joints"].shape[0])
    single = {
        k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == n else v)
        for k, v in output.items()
    }
    if prefix:
        # Drop the frames that repeat the kept ones, move the rest back to where the
        # kept clip ends, and append them to it.
        for key in ("posed_joints", "root_positions", "smooth_root_pos"):
            if key in single:
                single[key] = single[key].copy()
                single[key][..., 0] += r0[0]
                single[key][..., 2] += r0[1]
        if "foot_contacts" in prefix and prefix["foot_contacts"].shape[1] == 4:
            # A 4-channel source has no ToeEnd copies; keep its layout.
            single["foot_contacts"] = single["foot_contacts"][:, [0, 1, 3, 4]]
        # No cast: NumPy widens the result if needed, so the kept values stay exact.
        single = {k: np.concatenate([prefix[k], v[shared:]])
                  for k, v in single.items() if k in prefix}
    save_kimodo_npz(str(out_path), single)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MOCK_MODE:
        # Preload the model now so the first /generate skips the load.
        await asyncio.to_thread(_ensure_model, RESIDENT_MODEL)
    yield


app = FastAPI(title="Kimodo API", lifespan=lifespan)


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
    # Continue an existing clip: a base64 SOMA77 NPZ and how many of its
    # frames to keep. The result is those frames followed by the generated ones, and
    # constraint frame indices count over the result.
    continue_npz: Optional[str] = None
    continue_frames: Optional[int] = None


# Per-frame arrays of a SOMA77 clip and the shape of one frame. Other arrays in the
# NPZ to continue are ignored.
_CONTINUE_REQUIRED = {
    "root_positions": [(3,)],
    "posed_joints": [(77, 3)],
    "global_rot_mats": [(77, 3, 3)],
    "local_rot_mats": [(77, 3, 3)],
}
_CONTINUE_OPTIONAL = {
    "smooth_root_pos": [(3,)],
    "global_root_heading": [(2,)],
    "posed_joints_norootpos": [(30, 3)],
    "foot_contacts": [(6,), (4,)],
}
# Size limit for the clip to continue: about 10 minutes of float32 arrays.
MAX_CONTINUE_BYTES = 128 * 1024 * 1024


def _load_continue_npz(req: GenerateRequest) -> Optional[dict]:
    """The kept frames of the clip to continue, as per-frame arrays, or None."""
    if not req.continue_npz:
        return None
    import base64
    import io
    import math
    import zipfile
    from numpy.lib import format as npy

    too_big = f"The NPZ to continue is larger than {MAX_CONTINUE_BYTES // 2**20} MB."
    if len(req.continue_npz) * 3 // 4 > MAX_CONTINUE_BYTES:
        raise ValueError(too_big)
    known = {**_CONTINUE_REQUIRED, **_CONTINUE_OPTIONAL}
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(req.continue_npz))) as zf:
        names = set(zf.namelist())
        for key in _CONTINUE_REQUIRED:
            if f"{key}.npy" not in names:
                raise ValueError(f"The NPZ to continue has no {key!r} array.")
        keys = [k for k in known if f"{k}.npy" in names]
        if sum(zf.getinfo(f"{k}.npy").file_size for k in keys) > MAX_CONTINUE_BYTES:
            raise ValueError(too_big)

        # Check every header before loading any data: NumPy allocates the declared
        # shape up front, even when the file holds less.
        n, declared = None, 0
        for key in keys:                    # root_positions comes first and sets n
            with zf.open(f"{key}.npy") as fh:
                read_header = {(1, 0): npy.read_array_header_1_0,
                               (2, 0): npy.read_array_header_2_0}.get(npy.read_magic(fh))
                if read_header is None:
                    raise ValueError(f"The NPZ to continue has an unsupported {key!r} array.")
                shape, _, dtype = read_header(fh)
            if n is None and len(shape) == 2:
                n = shape[0]
            allowed = [("T" if n is None else n, *s) for s in known[key]]
            if shape not in allowed:
                raise ValueError(f"The NPZ to continue must be a SOMA77 clip: {key!r} has shape {shape}, "
                                 f"expected {' or '.join('(' + ', '.join(map(str, a)) + ')' for a in allowed)}.")
            if dtype.kind not in "fiub":
                raise ValueError(f"The NPZ to continue has a non-numeric {key!r} array ({dtype}).")
            declared += math.prod(shape) * dtype.itemsize
        if declared > MAX_CONTINUE_BYTES:
            raise ValueError(too_big)
        keep = n if req.continue_frames is None else req.continue_frames
        if not 0 < keep <= n:
            raise ValueError(f"continue_frames must be in 1..{n} for this clip.")

        clip = {}
        for key in keys:
            with zf.open(f"{key}.npy") as fh:
                clip[key] = npy.read_array(fh, allow_pickle=False)[:keep]
    return clip


def _frame_count(seconds: float, fps: float = 30) -> int:
    """Whole frames in a duration, rounded down. The tolerance keeps float error
    from losing a frame: 4.1 * 30 is 122.99999999999999. The HDA uses the same rule."""
    return int(seconds * fps + 1e-6)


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


def _cache_key(prompt: str, duration: float, model: str, constraints=None, segments=None,
               continue_from=None) -> str:
    key = {"prompt": prompt, "duration": duration, "model": model, "constraints": constraints}
    # Only timeline and continue requests carry these, so other keys are unchanged.
    if segments:
        key["segments"] = segments
    if continue_from:
        key["continue_from"] = continue_from
    payload = json.dumps(key, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@app.get("/health")
def health() -> dict:
    # An older server silently ignores request fields it does not know, so the HDA
    # checks `features` before it sends one of these.
    return {"status": "ok", "mock_mode": MOCK_MODE, "features": ["segments", "continue_npz"]}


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
    # Kimodo runs at 30 fps; a shorter prompt would get 0 frames.
    if not all(0 < d <= MAX_SEGMENT and _frame_count(d) >= 1 for d in durations):
        raise HTTPException(422, f"each prompt's duration must be in [1/30, {MAX_SEGMENT:g}] s.")
    if sum(durations) > MAX_TOTAL + 1e-6:   # allow float error in the sum
        raise HTTPException(422, f"total duration must be at most {MAX_TOTAL:g} s.")
    # Kimodo smooths the first prompt's root path on its own, which fails on 3 frames.
    if _frame_count(durations[0]) < KIMODO_MIN_FIRST_FRAMES:
        raise HTTPException(422, f"the first prompt needs at least {KIMODO_MIN_FIRST_FRAMES} frames "
                                 f"({KIMODO_MIN_FIRST_FRAMES}/30 s).")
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
        continue_from = (
            {"npz_sha256": hashlib.sha256(req.continue_npz.encode("ascii")).hexdigest(),
             "frames": req.continue_frames}
            if req.continue_npz else None
        )
        out_path = OUTPUT_DIR / f"{_cache_key(req.prompt, req.duration, req.model, req.constraints, segments, continue_from)}.npz"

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
