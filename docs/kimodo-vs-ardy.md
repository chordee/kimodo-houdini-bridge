# Kimodo vs ARDY

The `kimodo_motion` node can generate with two NVIDIA motion models: **Kimodo** (the
default `api` server) and **ARDY** (the optional `ardy-api` server; see
[Setup Guide](setup.md#5b-optional-the-ardy-backend)). Both use the SOMA skeleton, take
the same prompts and constraints, and write the same SOMA77 NPZ, so the node treats
their output the same way. This page compares how they behave inside the bridge, so
you can pick one per shot.

The numbers below come from a few single runs on one machine (see
[Test conditions](#test-conditions)). They show tendencies, not a benchmark.

## At a glance

| | Kimodo (`Kimodo-SOMA-RP-v1.2`) | ARDY (`ARDY-SOMA-RP-30FPS-Horizon60`) |
| --- | --- | --- |
| Generation | One diffusion pass per prompt, 100 steps | Autoregressive: 2 s windows, each seeing the last 8 s, 10 diffusion steps |
| Longest prompt | 10 s | 30 s (tested) |
| Prompt timeline | Native multi-prompt, 5-frame blend between prompts | Prompt changes snap to 2 s windows and take time to show |
| Constraints | root path, full-body, end-effector | Same types and HDA workflow |
| Continue an existing clip | Pins the new part's first 5 frames to the kept ones | Uses the kept frames as history; smoother seam in tests |
| Output | SOMA77 NPZ at 30 fps | Same, plus `fps` and `text` keys |
| Model choices in the menu | 4 (v1.2, v1.1, SEED v1.1, v1) | 1 |
| Weights | 1.1 GB | 0.73 GB |
| Setup | `api` service | Extra repo clone, image build and `--profile ardy` |

## Length

Kimodo generates at most **10 s per prompt**, as its documentation states. ARDY
generates in 2 s windows and limits each window's history to the last 8 s, inside
the 10 s window it was trained on, so one prompt can run longer. The bridge allows up
to **30 s**, the longest tested.

In 30 s ARDY clips with a single prompt:

- **Walking** never broke down into jitter, but it often stopped. Over four runs with
  seeds 0 to 3, two walked for all 30 s, one stood still from about 10 s to 20 s and then
  walked on, and one stopped after about 5 s for the rest of the clip. In the two
  earlier runs that walked throughout, hips height held between 0.94 and 1.00 m, foot
  skate stayed near 2 to 3 cm/s, and body acceleration stayed between 2.7 and 3.9 m/s².
- **An energetic dance** calmed down after about 10 s. Mean joint acceleration fell from
  about 16 m/s² in the first 10 s to 2.6–8.5 m/s² afterwards. This is the prompt losing
  energy, not jitter.
- **Hands** got slightly noisier after about 25 s. Finger-tip acceleration rose from
  2.2 to 7.2 m/s² while the body rose from 2.8 to 3.7 m/s², with no single spikes.

For long clips with changing action, split the clip into several prompts with the
[prompt timeline](../hda/README.md#prompt-timeline-optional) instead of one long prompt.

## Speed

| Request | Kimodo | ARDY |
| --- | --- | --- |
| 3 s, prompt only | 52.3 s | 39.1 s |
| 3 s, root path and full-body pose | 50.0 s | 37.9 s |
| 11 s timeline with 3 prompts and 2 waypoints | 170.8 s | 140.9 s |

Most of this time is the text encoder, which runs on the CPU in the default setup.
Encoding one prompt took 34 to 48 s. ARDY's diffusion is faster (10 steps against
Kimodo's 100), but that saves only about 10 to 13 s per prompt here. To speed up either
backend noticeably, speed up text encoding (a GPU encoder, or reusing encoded prompts).

## Constraints

Both backends accept the same constraint types, and the node authors them the same
way: JSON, a root path from input 0, or posed keyframes from input 1.

| Test | Kimodo | ARDY |
| --- | --- | --- |
| Waypoint at the end of a 3 s clip | 0.065 m off | 0.021 m off |
| Waypoints in the 11 s timeline | 0.03 m and 0.09 m off | 0.02 m and 0.01 m off |
| Full-body pose keyframe, mean / max joint error | 0.007 / 0.042 m | 0.007 / 0.042 m |

The full-body numbers match because both backends run the same post-processing, which
pins the model's 30 joints to the pose. The remaining error is in the finger tips,
which both fill in from the same relaxed hand pose when they expand the output to
SOMA77.

## Prompt timeline

The test timeline was "A person walks forward." for 4 s, "A person jumps in place." for
3 s, and "A person sits down on the floor." for 4 s.

| Segment | Kimodo (1 run) | ARDY (3 runs) |
| --- | --- | --- |
| Walk | 0.76 m/s | 0.77 m/s in each run |
| Jump | Jumped: hips up to 1.28 m, both feet above 10 cm for 9 frames | Jumped in 1 run (both feet above 10 cm for 6 frames, up to 0.16 m); the other 2 kept both feet down |
| Sit | Hips down to 0.12 m | Hips lowest 0.31, 0.11 and 0.60 m, so it sat fully in 2 runs |

ARDY can jump: with "A person jumps in place." alone it lifted both feet 0.25 m. In the
timeline it most likely had too little time to switch. ARDY gives each 2 s window the prompt that
holds the window's middle frame, so the 3 s jump got a single window after 4 s of
walking. Choosing the window's prompt by its start or end frame did not help: one got
a 0.11 m hop and then never sat down, the other did not jump either. Give a new
action in an ARDY timeline about 4 s or more (an estimate from this test).

Kimodo generates the segments one after another and blends 5 frames between them, so
each new prompt starts with a short transition.

## Resources

- Both backends share the one `text-encoder` service, about 14 GB of RAM.
- With both api servers running on a 6 GB RTX 2060, the two models used 2.2 GB of VRAM
  together, and each api container used about 1.6 GB of RAM.
- `ardy-api` starts only with `--profile ardy`, so it costs nothing when unused.

## Continuing a clip

Both backends can continue an existing clip (**Continue From NPZ** on the node), in
different ways:

- **ARDY** takes past motion as history by design, and the bridge seeds that history
  with the kept frames of the source clip. ARDY works on a latent encoding of that
  history, so its own version of the last kept frame is about 4 mm per joint off the
  real one. The bridge eases the first 10 new frames by that difference so the seam
  does not jump.
- **Kimodo** has no history input. The bridge does what Kimodo's multi-prompt mode does
  between prompts: the new part starts on the last 5 kept frames, pinned with full-body
  and hand and foot constraints, with the root moved to the origin and the start
  heading taken from those frames. The new part is then moved back and joined on.

Each backend continued a Kimodo clip ("A person turns around and walks back.", 4 s,
after 120 kept frames) and an ARDY clip ("A person walks forward.", 4 s, after 150
kept frames, with a waypoint 120 frames after the seam), one run each except where
noted:

| | Kimodo | ARDY |
| --- | --- | --- |
| Kept frames | Bit-identical to the source | Bit-identical to the source |
| Turn around | Turned 177° | Turned 179° |
| Waypoint error | 0.047 m | 0.025 m |
| Joint acceleration at the seam | 2.4 and 5.5 m/s² | 1.4 to 1.6 m/s² (4 runs) |
| Seam against the rest of its clip | 14th and 99th percentile | Below the median in every run |

Without the ease, ARDY's seam was 10 to 11 m/s² in the same 4 runs, the largest in
every clip. Easing over 5, 10 or 20 frames gave much the same result; the bridge uses
10. Over the eased frames the acceleration peaked at 2.9 to 3.2 m/s², below each
clip's 95th percentile, and the waypoint error did not change. Kimodo's seam matched
the motion around it in the Kimodo clip; in the ARDY clip it was above the 95th
percentile of 3.8 m/s².

Continuing with Kimodo accepts only the constraint types the node builds (`root2d`,
`fullbody-global` and `ee-global`), because the bridge moves each constraint into the
new part's space.

## Setup and maintenance

- ARDY needs its own repository clone and image, because it pins different Python
  packages than Kimodo (for example `transformers` 5.8.1 against 5.1.0). Upstream
  tests ARDY on Ubuntu; the bridge runs it in Docker.
- The ARDY prompt timeline wraps ARDY's private `_generate_window` method, and
  continuing a clip reimplements ARDY's generation loop on its private methods, so an
  ARDY update can break either.
- The Kimodo prompt timeline works around a Kimodo bug that crashes on constraints with
  no frames in a segment (`nv-tlabs/kimodo#57`). The workaround can go once that is
  fixed upstream; [#18](https://github.com/chordee/kimodo-houdini-bridge/issues/18) tracks it.

## Which to use

- **Kimodo** (the default): clips up to 10 s, timelines that change action quickly, and
  when you want to choose between model versions.
- **ARDY**: continuous motion longer than 10 s, extending or redoing part of an existing
  clip, and when waypoint accuracy matters most. In timelines, give each ARDY prompt more
  time.

## Test conditions

- RTX 2060 with Max-Q Design (6 GB), Windows 11 with Docker Desktop, and the text encoder
  on the CPU.
- Kimodo at `e1c219c` and ARDY at `e706e27`, through this bridge's server and the
  `kimodo_motion` HDA built with Houdini 21.0.729.
- Each number is from one generation unless the text gives a run count. The server
  sets no seed, so repeating a request gives a different motion, and the walking and
  timeline results above show the variation between runs is large. The 30 s CLI clips and the prompt-rule comparison used seed 0.
- During the speed tests the host had little free RAM (about 1 GB), which may have slowed
  the CPU text encoder.
- Metrics come from the NPZ joint positions: hips speed and height, the lower toe's
  height, finger-tip and body acceleration from second differences, and foot skate as
  horizontal foot speed on frames the model marks as in contact.
