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

    for key in ("posed_joints", "global_rot_mats"):
        if key not in prefix:
            raise ValueError(f"Continuing with Kimodo needs {key!r} in the NPZ.")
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


def _infer_kimodo(req: "GenerateRequest", out_path: pathlib.Path) -> None:
    """Mirrors kimodo/scripts/generate.py main(). With continue_npz, the new clip
    opens on the kept frames (see _kimodo_continue_constraints)."""
    import torch
    from kimodo.exports.motion_io import save_kimodo_npz

    model = _ensure_model(req.model)
    timeline = _timeline(req)
    texts = [p for p, _ in timeline]
    num_frames = [int(float(d) * model.fps) for _, d in timeline]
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
        single = {k: np.concatenate([prefix[k].astype(v.dtype), v[shared:]])
                  for k, v in single.items() if k in prefix}
    save_kimodo_npz(str(out_path), single)


def _ardy_continue(model, init_feats, total, text_for_window, motion_mask, observed_motion,
                   num_steps, cfg_weight, crop):
    """ARDY's __call__ generation loop, seeded with an existing clip.

    __call__ refuses an init history together with history cropping, but a
    continuation needs both: the existing clip as history, and cropping so a long
    continuation stays inside the 10 s trained window. This follows __call__ step
    for step: the existing frames are encoded into the latent history once, and the
    history then stays latent and is cropped each window. It calls ARDY's private
    methods, so it depends on ARDY's internals (checked at e706e27).
    """
    import torch
    from ardy.model.ardy_model import translate_normalized_root_motion

    device = model.device
    hz, patch = model.gen_horizon_len, model.num_frames_per_token
    init_len = init_feats.shape[1]
    steps = int(np.ceil((total - init_len) / hz))
    num_gen = steps * hz + init_len
    motion_len_pad = torch.tensor([int(np.ceil(total / patch)) * patch], device=device)
    motion_pad_mask = torch.arange(num_gen, device=device) < motion_len_pad[:, None]

    if motion_mask is not None:
        motion_mask, observed_motion = motion_mask[:, :num_gen], observed_motion[:, :num_gen]
    history, global_transl, heading = model._encode_init_history(init_feats, 1)
    indices = list(range(num_steps))[::-1]
    num_steps_t = torch.tensor([num_steps], device=device)
    model.diffusion.calc_diffusion_vars(model.diffusion.space_timesteps(num_steps_t[0])[0])
    generation_len = torch.ones(1, device=device, dtype=torch.long) * hz

    for step in range(steps):
        end = step * hz + init_len
        start = max(0, end - crop)
        text_feat, text_pad_mask = text_for_window(end)
        history = model._generate_window(
            history, global_transl, start, end, num_gen, text_feat, text_pad_mask, heading,
            motion_mask, observed_motion, num_steps_t, cfg_weight, indices,
            progress_bar=lambda iterable: iterable,
        )
        center = (end + generation_len - 1).clamp(min=0)
        history, center_pos, new_root_motion = model._recenter_history(history, center, requantize=True)
        global_transl = global_transl + center_pos
        headings = model.motion_rep.get_root_heading_angle(
            model.motion_rep.global_root_stats.unnormalize(new_root_motion))
        heading = headings[:, max(0, new_root_motion.shape[1] - crop)]

    root_motion, latent_body = model.hybrid.get_root_and_latent_body_motion_from_hybrid(history)
    history = model.hybrid.get_hybrid_motion_from_root_and_latent_body_motion(
        translate_normalized_root_motion(root_motion, global_transl, model.motion_rep), latent_body)
    motion = model.hybrid.get_explicit_motion_from_hybrid_autoregressive(
        history, motion_pad_mask, motion_len_pad, motion_mask=motion_mask, crop_history_length=crop)
    return motion[:, :total]


# Frames over which a continuation eases from the kept clip into ARDY's motion.
ARDY_SEAM_FADE_FRAMES = 10


def _ease_onto_kept(output, last_kept_local, last_kept_root, skeleton):
    """Ease generated frames onto the last kept frame.

    ARDY works on a latent encoding of the kept frames, so its own version of the
    last kept frame (output's frame 0) is a few millimetres off the real one, and
    splicing the real frames onto its motion shows as a jump in speed. Apply the
    difference at frame 0 to the generated frames and fade it out over
    ARDY_SEAM_FADE_FRAMES, then rerun forward kinematics.
    """
    import torch
    from ardy.geometry import axis_angle_to_matrix, matrix_to_axis_angle

    local, root = output["local_rot_mats"][0], output["root_positions"][0]
    target = torch.as_tensor(last_kept_local, dtype=local.dtype, device=local.device)
    offset = torch.as_tensor(last_kept_root, dtype=root.dtype, device=root.device) - root[0]
    rotvec = matrix_to_axis_angle(target @ local[0].transpose(-1, -2))
    t = torch.arange(local.shape[0], device=local.device, dtype=local.dtype)
    w = 0.5 * (1 + torch.cos(torch.pi * (t / ARDY_SEAM_FADE_FRAMES).clamp(max=1)))
    local = axis_angle_to_matrix(w[:, None, None] * rotvec) @ local
    root = root + w[:, None] * offset
    global_rot_mats, posed_joints, _ = skeleton.fk(local[None], root[None])
    output.update(local_rot_mats=local[None], root_positions=root[None],
                  global_rot_mats=global_rot_mats, posed_joints=posed_joints)
    if "smooth_root_pos" in output:
        output["smooth_root_pos"] = output["smooth_root_pos"].clone()
        output["smooth_root_pos"][0, :, [0, 2]] += w[:, None] * offset[[0, 2]]


def _infer_ardy(req: "GenerateRequest", out_path: pathlib.Path) -> None:
    """Mirrors ardy/scripts/generate.py main() with its defaults, for one sample.
    With continue_npz, the existing clip seeds the history (see _ardy_continue)."""
    import torch
    from ardy.motion_rep.tools import length_to_mask
    from ardy.postprocess import post_process_motion
    from ardy.skeleton import SOMASkeleton30
    from ardy.tools import to_numpy

    model = _ensure_model(req.model)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rep = model.motion_rep
    fps = rep.fps
    hz, patch = model.gen_horizon_len, model.num_frames_per_token
    # Same history budget as generate.py: the trained window is 10 s, so each
    # autoregressive step sees at most 10 s minus the generation horizon.
    window = (int(10 * fps) // patch) * patch
    history_frames = ((window - hz) // patch) * patch

    # Frames of an existing clip to keep at the start of the result, unchanged.
    prefix = _load_continue_npz(req)
    keep = len(prefix["root_positions"]) if prefix else 0
    if prefix and keep < patch:
        raise ValueError(f"Continuing needs at least {patch} frames of the existing clip.")
    # ARDY's history is in whole tokens, so generation starts at the last token
    # boundary inside the kept frames; the few generated frames that overlap the
    # kept ones are dropped.
    seed = keep // patch * patch

    timeline = _timeline(req)
    seg_frames = [int(float(d) * fps) for _, d in timeline]
    seg_ends = np.cumsum(seg_frames)
    total = keep + int(seg_ends[-1])

    # Constraint frames count over the whole result. Only generated frames take
    # constraints, so drop any on kept frames or past the end (the second crop_move
    # moves the frames back to result numbering).
    constraint_lst = [c.crop_move(keep, total).crop_move(-keep, total)
                      for c in _build_constraints(req.constraints, model)]
    constraint_lst = [c for c in constraint_lst if len(c.frame_indices) > 0]
    cond_len = total + hz
    observed_motion, motion_mask = None, None
    if constraint_lst:
        observed_motion, motion_mask = rep.create_conditions_from_constraints_batched(
            constraint_lst, torch.tensor([cond_len], device=device), to_normalize=True, device=device,
        )

    # Encode each prompt once. Each 2 s window takes the prompt whose segment holds
    # the window's middle frame (counted from the start of the new frames).
    text_feat, text_pad_mask = model._encode_text([p for p, _ in timeline])

    def segment_at(window_start):
        mid = window_start - keep + hz // 2
        return min(int(np.searchsorted(seg_ends, mid, side="right")), len(timeline) - 1)

    with torch.no_grad():
        if prefix:
            # Seed with at most one history budget of the kept frames, the most
            # history any window sees, so the first window's heading is the heading
            # at the start of its history, as in __call__. `off` maps the loop's
            # frame numbers back to the result's.
            off = seed - min(seed, history_frames)
            local77 = torch.tensor(prefix["local_rot_mats"][off:seed], dtype=torch.float32, device=device)
            local = model.skeleton.from_SOMASkeleton77(local77) \
                if isinstance(model.skeleton, SOMASkeleton30) else local77
            root = torch.tensor(prefix["root_positions"][off:seed], dtype=torch.float32, device=device)
            init_feats = rep(local[None], root[None], to_normalize=True)

            def text_for_window(window_start):
                k = segment_at(window_start + off)
                return text_feat[k:k + 1], text_pad_mask[k:k + 1]

            motion = _ardy_continue(
                model, init_feats, total - off, text_for_window,
                motion_mask[:, off:] if motion_mask is not None else None,
                observed_motion[:, off:] if observed_motion is not None else None,
                int(model.diffusion.num_base_steps), (2.0, 2.0), history_frames,
            )
            # One frame early: ARDY's own version of the last kept frame, for the seam.
            output = rep.inverse(motion[:, keep - 1 - off:total - off], is_normalized=True)
        else:
            # A fresh clip runs ARDY's own batch generation. For a timeline, swap in
            # each window's prompt by wrapping ARDY's private _generate_window, so this
            # depends on that method's signature.
            generate_window = model._generate_window

            def window_with_segment_prompt(history_sequence, global_transl, history_start_frame,
                                           history_end_frame, total_frames, _text_feat, _text_pad_mask,
                                           *args, **kwargs):
                k = segment_at(history_end_frame)
                return generate_window(history_sequence, global_transl, history_start_frame,
                                       history_end_frame, total_frames, text_feat[k:k + 1],
                                       text_pad_mask[k:k + 1], *args, **kwargs)

            lengths = torch.tensor([total], device=device)
            model._generate_window = window_with_segment_prompt
            try:
                motion = model(
                    ["unused: text_feat is given"],
                    total,
                    num_denoising_steps=int(model.diffusion.num_base_steps),
                    pad_mask=length_to_mask(lengths),
                    first_heading_angle=torch.zeros(1, device=device),  # facing +Z
                    motion_mask=motion_mask[:, :total] if motion_mask is not None else None,
                    observed_motion=observed_motion[:, :total] if observed_motion is not None else None,
                    cfg_weight=(2.0, 2.0),
                    text_feat=text_feat[:1],
                    text_pad_mask=text_pad_mask[:1],
                    crop_history_length=history_frames,
                )
            finally:
                del model._generate_window   # back to the class method
            output = rep.inverse(motion, is_normalized=True)

    # Post-process only the generated frames; kept frames stay as they were.
    # When continuing, output starts one frame early, at the last kept frame.
    first = keep - 1 if keep else 0
    new_constraints = [c.crop_move(first, total) for c in constraint_lst]
    output.update(post_process_motion(
        output["local_rot_mats"], output["root_positions"], output["foot_contacts"],
        model.skeleton, constraint_lst=new_constraints or None,
    ))
    if isinstance(model.skeleton, SOMASkeleton30):
        output = model.skeleton.output_to_SOMASkeleton77(output)
    if prefix:
        _ease_onto_kept(output, prefix["local_rot_mats"][keep - 1], prefix["root_positions"][keep - 1],
                        getattr(model.skeleton, "somaskel77", model.skeleton))
    output = to_numpy(output)
    single = {
        k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == 1 else v)
        for k, v in output.items()
    }
    if prefix:
        # Frame 0 is ARDY's version of the last kept frame; the kept frame stays.
        single = {k: np.concatenate([prefix[k].astype(v.dtype), v[1:]]) for k, v in single.items() if k in prefix}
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
    model: str = "soma-rp" if BACKEND == "kimodo" else "soma"   # each backend's short name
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


def _load_continue_npz(req: GenerateRequest) -> Optional[dict]:
    """The kept frames of the clip to continue, as per-frame arrays, or None."""
    if not req.continue_npz:
        return None
    import base64
    import io
    data = np.load(io.BytesIO(base64.b64decode(req.continue_npz)))
    for key in ("local_rot_mats", "root_positions"):
        if key not in data.files:
            raise ValueError(f"The NPZ to continue has no {key!r} array.")
    n = len(data["root_positions"])
    if data["local_rot_mats"].shape[1:] != (77, 3, 3):
        raise ValueError("The NPZ to continue must be a SOMA77 clip.")
    keep = n if req.continue_frames is None else req.continue_frames
    if not 0 < keep <= n:
        raise ValueError(f"continue_frames must be in 1..{n} for this clip.")
    return {k: data[k][:keep] for k in data.files if data[k].ndim > 0 and len(data[k]) == n}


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
    # The backends share OUTPUT_DIR and a model alias such as the default "soma-rp",
    # so keep their keys apart; Kimodo keys are unchanged.
    if BACKEND != "kimodo":
        key["backend"] = BACKEND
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
    # Both backends run at 30 fps; a shorter prompt would get 0 frames.
    if not all(1 / 30 <= d <= MAX_SEGMENT for d in durations):
        raise HTTPException(422, f"each prompt's duration must be in [1/30, {MAX_SEGMENT:g}] s for the {BACKEND} backend.")
    if sum(durations) > MAX_TOTAL:
        raise HTTPException(422, f"total duration must be at most {MAX_TOTAL:g} s.")
    # Kimodo smooths the first prompt's root path on its own, which fails on 3 frames.
    if BACKEND == "kimodo" and int(durations[0] * 30) < KIMODO_MIN_FIRST_FRAMES:
        raise HTTPException(422, f"the first prompt needs at least {KIMODO_MIN_FIRST_FRAMES} frames "
                                 f"({KIMODO_MIN_FIRST_FRAMES}/30 s) for the kimodo backend.")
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
