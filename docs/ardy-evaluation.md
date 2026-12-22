# ARDY evaluation

[ARDY](https://github.com/nv-tlabs/ardy) is a second NVIDIA motion model on the SOMA
skeleton. It generates autoregressively, 2 s at a time over the last 8 s of motion, so
it is not bound to Kimodo's 10 s per prompt, and it can take an existing clip as
history. The bridge ran it as a second backend for testing. It was not kept: in these
tests it gave no gain over Kimodo for offline clips in Houdini, and it cost a second
image and a dependence on ARDY's private methods.

The ARDY backend is kept at the `ardy-backend-eval` tag (commit `d320f95`), with its
setup steps, if you want to test a newer ARDY release the same way.

## Results

All runs used `ARDY-SOMA-RP-30FPS-Horizon60` at `e706e27` and `Kimodo-SOMA-RP-v1.2` at
`e1c219c`, on a 6 GB RTX 2060 with the text encoder on the CPU. The server sets no
seed, so each run differs, and most results below are from a few runs.

| Question | ARDY | Kimodo |
| --- | --- | --- |
| Does one prompt keep going past 10 s? | Walking stopped part way in 2 of 4 runs of 30 s. "a person running forward" slowed to a stop after 2 to 3 s in all 6 runs, including 2 through ARDY's own `generate.py`. | Not applicable: 10 s per prompt. |
| Does a prompt timeline change action? | Walk 4 s, jump 3 s, sit 4 s: jumped in 1 of 3 runs. Run 4 s, jump 4 s, fall 4 s, stand up 3 to 5 s: never jumped in 2 runs, fell once. | Walk, jump, sit: jumped in 3 of 4 runs, one of them a small hop; walked and sat in all. Run, jump, fall, stand up: the first three; it stayed on the ground. |
| Can it continue an existing clip? | Yes. Seam acceleration 1.4 to 1.6 m/s² over 4 runs, after a 10-frame ease the bridge added. | Yes, by pinning the first 5 new frames to the kept ones. Seam 2.4 and 5.5 m/s² in 2 runs. |
| Waypoint error | 0.01 to 0.03 m | 0.03 to 0.09 m |
| Time for a 3 s prompt | 39 s | 52 s |

Most of the time is the CPU text encoder, shared by both models (34 to 48 s per
prompt), so ARDY's 10 diffusion steps against Kimodo's 100 saved only 10 to 13 s.

ARDY's main strength, real-time streaming with live steering, does not apply to a
node that generates a whole clip per cook.

## Cost of keeping it

- Its own repository clone and Docker image, because it pins different Python packages
  than Kimodo (for example `transformers` 5.8.1 against 5.1.0).
- About 14 GB of RAM for the shared text encoder plus 1.6 GB per api container, which is
  hard to fit next to Houdini on a 40 GB machine.
- The timeline and continuation code called four private ARDY methods
  (`_generate_window`, `_encode_init_history`, `_recenter_history` and `_encode_text`),
  so an ARDY update could break them.

## Testing a newer release

Check the two failures first, since they decided this evaluation:

1. Generate "a person running forward" for 8 s a few times and measure the root speed
   per second. Here it dropped to near 0 after 2 to 3 s every time.
2. Run a timeline whose prompts need distinct actions, such as run, jump, fall and
   stand up, and check that each action appears.

If both pass, restore the backend from the `ardy-backend-eval` tag and repeat the other rows above.
