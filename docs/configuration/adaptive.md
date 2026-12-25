# Adaptive expert tier

[简体中文](../zh/configuration/adaptive.md)

Flash-Next and Qwen4-35B-A3B. When the GPUs hold part of the experts, the adaptive tier counts what the conversation routes to and, in rounds
beside decode, moves the most used experts into VRAM. When the expert cache holds them all, it counts from the start and moves experts once a long
context's KV has taken part of the cache (elastic KV). The defaults are the fastest measured here.

## How a round works

Routing counts rank the experts outside VRAM. A round replaces the least-used residents with the most-used missing experts.
On one GPU, layers whose expert blobs have the same size rank together and can take each other's slots. With a layer split, or
with a peer GPU and layers of different sizes, each layer chooses its own replacements. With a peer GPU, the main card takes
its share first.

When blob sizes differ between layers on one GPU, a round also counts long-run use: every 48 rounds it adds the logarithm of
that block's counts to an average, which joins the recent counts in the ranking. The less the recent counts resemble the
average, the less it weighs, so a long stretch on one topic does not hold its experts against the next. It starts empty with
each engine start.

With a full, page-locked RAM mirror on one GPU, a server round takes effect in the next window. The mirror already holds the
outgoing experts, so the incoming ones are copied straight into their slots in layer order, and each layer waits for its own copies.
When evicted experts need a RAM copy first, a round spans three windows: it saves them, loads the incoming experts on a side
stream, then uses them. Counts decay after each round. Moving experts can
change rounding, so generated tokens may vary between runs.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with a layer split | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | 96 | Bigger rounds catch up faster and move more bytes (about 2.6 MiB per NVFP4 expert each way). The RAM copy keeps four times N free places. |
| `peer-adapt-swaps` | `adapt-swaps` | Same, on the peer's link. `0` freezes the peer tier. |
| `adapt-decay` | 0.85 (0.7 with a layer split) | Lower follows topic changes sooner. Higher keeps a long-run placement. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

Smaller rounds can win where the card is small, since each round moves fewer experts over the link. [qwada-probe](../probe.md) tries these values on your machine, small rounds included.

## PCIe share during decode

The single-GPU host planner defaults to `--exp pcie_balance=2`. For experts outside VRAM it estimates the CPU and GPU shares
across layers with matching expert formats and dimensions, then adjusts each layer independently. Device planning, peer GPUs and layer splits skip this estimate. Timing can affect rounding and generated tokens even when adaptive swaps are off.

Use `--exp pcie_balance=0` to keep the fixed share from the startup probe. In JSON, set `"exp": "pcie_balance=0"` in `engine`.
Use `--exp pcie_balance=1` for per-layer adjustments alone.

## Flash-Next prompt routing

For single-GPU Flash-Next, try `--exp prompt_seed=1` or set `"exp": "prompt_seed=1"` in `engine`.
Remove the option or set `--exp prompt_seed=0` to restore the default.

When adaptive swaps are enabled, prompt routing counts give up to 32 nonresident experts a head start.
The experiment raises that limit to 320 if the cosine similarity between the prompt counts and recent
expert usage falls below one third. Empty histories keep the normal limit. A prompt without routing
counts skips this step. The swap schedule is unchanged. Placement can change rounding and generated
tokens. See the [development comparison](../precision/ada.md).
