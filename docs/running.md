# Running the server

[简体中文](zh/running.md)

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/qwada --help`. Several models: [models and the router](configuration/models.md).

## Start-up

The API and page come up before the weights load. With `--config`, the server preloads the first entry by default, `--model NAME` selects
the entry to preload, and `--lazy` waits for a request. The header, `/health`, and `/metrics` show load progress. Requests wait for the
requested model and get a 503 if that load fails. A failed eager load stops a single-model server. With several models configured,
the server stays up so clients can request another model. The engine finds its install root from the executable, so `data/` belongs
beside `bin/`. Use `--expert-profile` to set a different expert profile. [Supported startup commands](configuration/models.md)

## Concurrent requests: `--parallel N`

`--parallel N` (1 to 8) serves N requests at once in batch slots. Further requests wait in arrival order. `--max-context` is shared:
each slot holds `max-context / N` tokens (`--parallel 4 --max-context 262144` gives four slots of 65,536). A request longer than its slot
is refused with a 400 that names the length. `--slot-full-context` gives every slot the whole `--max-context`, at N times the KV cache once all are full.
A request whose K/V has no room beside the running ones waits until one of them ends.

Every slot drafts for its own request, and the slots' tokens and drafts share windows of up to eight rows, or 16 on
Qwen4 while one GPU holds every expert. One graph drafts for all slots. With DFlash2, each slot keeps its own drafter context (11 MiB on
Qwen4, 42 MiB on Flash-Next). The likeliest drafts get the free rows, as many as pay for the window time they add. A request that runs alone decodes
as it does without `--parallel`, but with a smaller expert cache when the experts do not all fit in VRAM.

On one GPU, a slot takes VRAM for its state, KV and draft KV with its first request, out of the expert cache. A finished conversation
stays in its slot until other requests have run for 15 seconds. It then moves to RAM, beside the next request if there
is one, and the experts get the slot's VRAM back.
When a new prompt of up to 4,096 tokens takes over a long conversation's slot, it is read at once: the VRAM goes back to the experts beside its
reply, when the long conversation has been copied to RAM. Shared RAM (`kv-ram-mib`) goes back when another conversation needs it.
The start-up plan sets aside about 54 MiB per slot for window graphs, and 108 MiB for 16-row windows.

Each slot keeps up to four checkpoints: the end of the system prompt, so requests that share a long one read it once, the ends of the last two
prompts, so a last message that is sent again changed is all that is read, and one short of the end of a long message, so the same text with
another question at its end is read from there: about its last 1,000 to 2,000 tokens, 2,000 to 3,000 with DFlash2. A follow-up reads only its new message, whether the earlier prompts
were read alone, beside replies or together with others. It goes back to the slot that holds its conversation when that slot is free, also when
the client sends the last reply back without its thinking; otherwise the conversation is copied into another slot.

### Prompts beside decoding slots

A part of up to 32 new tokens (`short-read`), such as a chat message, is read as extra rows of the slots' own windows, so the replies in
progress do not stop for it ([rounding](precision/joint-reads.md#short-messages-beside-decoding-slots)).

Otherwise a prompt of up to 16,384 tokens takes the GPU, and stops between two layers for one window of the slots at a time. The replies go on
more slowly while it is read, and its first token comes later than on an idle engine. A longer prompt is read beside the slots, on its own thread,
while they keep decoding. Requests that arrive meanwhile and are shorter go first at the end of the current chunk, together at most half
of what the read has left. A read gives way like this twice, and once more for every 65,536 tokens it reads.

### Prompts that wait together

When the expert cache holds less than half of the experts at start-up, prompts that wait at the same time are read as one chunk of up to 2,048
new tokens (8,192 on Mistral 5). They share each expert's copy from RAM, so all of them finish sooner than one after another. A request that arrives
alone starts at once and is not held back for others. Text prompts join in arrival order, each with at most four times the shortest
one's new tokens; a follow-up counts only what its conversation does not hold yet. A prompt with fewer than 65 new tokens does not start a
joint read. Each prompt keeps its own KV and state; [rounding can differ](precision/joint-reads.md) as with any other chunk size.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s.
Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc`: drafts accepted over drafts offered. `dl`: tokens per window. Both are absent when the request did not draft.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit`: expert cache hit rate. `pcie`: share of routed experts read over PCIe.

The engine's own `qwada ...` lines go to `~/.cache/qwada/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file); `[server] engine log: PATH` names it when the engine fails to start. Above 16 MiB it is
set aside as `engine-DATE-TIME.log` at the next start, and `log-keep-months` (6) says when that one is deleted. The folder also holds
the conversation cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine and
`qwada-vision` read the vision projector inside it.

## The stats page

The server's address serves a page, updated every second from `/metrics`, `/slots` and `/api/logs`: GPU load, power, VRAM and temperature,
RAM and disk, decode and prefill rates with 60 s charts, in total and for each slot, the newest requests, and the console lines.
With several slots the charts stack them, so the top edge is the total; **Slot 1**, **Slot 2** and so on beside **Speed** show or hide a slot
in both. A reply that ends between two updates appears with its own rate.
Beside each **Best**, **Avg** is the mean of the measured rates in the model's last 50 completed requests. Each request
has equal weight. Prefill counts only newly read tokens and skips fully cached prompts. Hover over **Avg** for the sample count.

The **Cache** tab shows the last inventory taken between requests. Parked conversations and saved disk snapshots can overlap.
RAM usage includes retained buffers. Idle batch slots are outside the RAM budget. Disk usage covers all models in the cache
directory, while saved counts and tokens refer to the loaded model. Evictions count from model load. Recent activity covers
up to 50 cache events in the log, including restore times and reused blocks. Without engine inventory the tab shows the last
logged RAM reading when available.

**Test chat** opens a plain text chat with the running model, to see that it answers. Closing the window discards it. **Speed test**
opens a page that [measures the models of the config](speedtest.md) and keeps the results.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. Only the system prompt's and the last three turns' states are stored. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first), and a
write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.
The web UI's **Saved chats** row shows what the folders of all models take, and **Clear…** deletes the files.

With `--conversation-cache-dynamic`, `--conversation-cache-mib` caps parked RAM (0 still disables the RAM tier).
The full expert mirror can start without budgeting for the entire cap. Set `--conversation-cache-min-free-mib` to the
desired available RAM. The higher of that target and the system reserve applies, with 1 GiB added to the reserve for
disk caching. The engine checks between requests and while idle, releasing reusable buffers and then dropping the
oldest parked conversations. Other allocations can temporarily push available memory below the target.
With disk caching enabled, large snapshots can transfer K/V in chunks. Checkpoints and transfer buffers still need RAM.
A failed direct restore resets the partial session and reads the prompt again.

With dynamic caching, the engine starts capture after a reply when no request is waiting. A solo session can
keep a complete snapshot in spare RAM and park it without another copy. A new prompt can interrupt RAM capture between layers or
pause a disk save after a whole block. Continuing the conversation can reuse completed disk blocks. Switching
conversations may wait for the outgoing save. Only published snapshots can be restored.

Switching models unloads the old engine first. It finishes outstanding disk writes before releasing the GPU.
RAM buffers are process-local. Returning to a model can restore its eligible disk snapshots from that model's
cache directory. A new model must still load its weights and process its own prompt.

As a conversation grows, a streamed save can reuse complete 4,096-cell K/V blocks from the same saved state.
It skips copying and hashing unchanged blocks, refreshes the mutable tail and writes new checkpoints. Rewinding
shortens the reusable prefix. If the source snapshot has been evicted, normal copying resumes. The store retires
the previous snapshot only after checking and publishing the new index. It can defer a save when the disk
checkpoint is within 4,096 tokens of the current checkpoint.

DFlash2 can save its recent attention window with the live session and turn checkpoints. It adds up to about
10 MiB per captured state on Qwen4 or 40 MiB on Flash-Next. The window is optional. If it is absent, or the
drafter weights, quantization or position differ, the target can still resume and the drafter rebuilds its window
as tokens are processed.

For [Qwen4 DMTP](models/qwen4-35b-a3b.md), `--exp dmtp_cache=1` also saves the four sliding windows
(up to 16 MiB per state) and the final layer's full BF16 prefix (2 KiB per token). Checkpoints on the same
branch share completed 4,096-token pages in RAM. The disk store reuses identical pages and saves the
partial page with each checkpoint. A restore without a compatible prefix or enough GPU memory uses native MTP.
The option is off by default. Copying the prefix and running the additional draft layers can outweigh
the time saved by accepting more proposals.

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees VRAM for other programs. The process, its RAM copy of the experts and the
conversations stay, and the next request wakes it in seconds.

- **Linux:** all of its VRAM. The driver moves the GPU state to host memory; the server stays awake when that would not fit in free RAM
  with 8 GiB to spare. WSL2's driver cannot do this, so the server stays awake there.
- **Windows:** the expert cache, most of its VRAM. Dense weights, KV and buffers stay on the card, because the driver cannot suspend a
  process there.

With `--exclusive-cuda`, CUDA programs that start during the sleep see the GPU. VRAM they still hold at the wake is missing from the
expert cache until the next sleep or restart.

The web UI's **Sleep** panel turns idle sleep on and off, sets its time and puts the model to sleep or wakes it now. Over HTTP, `POST
/v1/sleep` does the same: `{"idle_seconds": 300}` sets the time (0: off), `{}` sleeps now, and `POST /v1/load` wakes. Both change
every model until the server restarts, or for good once [saved](#settings-in-the-web-ui); the config's `idle-sleep` is what a start uses. `--idle-unload` ends the process instead, which frees everything on both.

## Settings in the web UI

With `--config`, the **Settings** button opens a page with a draft of the config. You can try settings without touching the file, and save
them when they work. The **i** beside a setting explains it, and a dot marks one that differs from what is running.

| Button | What it does |
| --- | --- |
| **Load** | Fills the draft from a config file in the same folder, or from the running settings. Nothing else changes. |
| **Apply** | Puts the draft to work and leaves the file alone. It reads **Reload and apply** when the model has to start again. |
| **Save** | Writes the draft to its file, applied or not. The file from before the first change stays beside it as `.bak`. |
| **Save as…** | Writes a new file and goes on with that one. The page shows the command that starts the server with it. |

- **At once:** sampling defaults and penalties, the default answer and thinking lengths, idle sleep, idle unload, exclusive CUDA.
- **After a reload:** slots, context, image and video tokens, the n-gram table, drafter, K/V format, RAM and disk for conversations, the VRAM
  and RAM reserves, the GPU, and most settings the page does not show. The running requests end first, and requests that arrive meanwhile wait. If the
  engine does not start, the server goes back to what ran before; the draft stays, and the page shows the reason.
- **After a server restart:** the file's `server` settings, such as the port, the address and [PermiVox](configuration/tool-review.md). The page names those that differ
  and offers the [restart](#stopping-and-restarting-the-server).

A file may list other models. Waiting requests then go to the model of the same name, and fail when there is none. The page names the
settings it does not show when they differ from the running ones. It does not change settings given on the command line. **Save** asks first
when another program changed the file, and refuses settings that would not start. The page's **Sleep** and **Exclusive CUDA** panels act at
once; **Save** keeps their changes too.

Over HTTP, `GET /v1/settings` reads the draft and `POST /v1/settings` changes it (`{"model": NAME, "values": {"temperature": 0.7, "slots":
2}}`). `POST` to `/v1/settings/load` (`{"config": "other.json"}`), `/apply`, `/save` (`{"name": "new.json", "overwrite": true}`, both
optional) and `/preview`, which tells what the draft takes, do the rest.

## Stopping and restarting the server

Press Ctrl+C or Ctrl+Break in the terminal, or **Stop** on the page. New requests get a 503 from then on, and so do requests that wait
for another model. The engine writes its conversations to the disk cache if that is on, and gives a reserved GPU back.

- **Ctrl+C, Ctrl+Break, SIGTERM:** running replies end with an error. Press again and everything ends at once: conversations not yet on disk
  are lost.
- **Stop:** the page asks whether running requests may finish first. Ctrl+C cuts that wait short.
- **Restart:** the same, and the server then starts again in the same terminal, with the model that was running. It takes the config file that
  **Settings** shows, as saved. A file that would not start is refused while the server still runs. Refused requests are told to come back
  (`Retry-After`). The page returns by itself, also on a changed port. Ctrl+C meanwhile leaves it at the stop.
- **Closed terminal:** like Ctrl+C. Windows ends the server after about 5 seconds; an engine that needs longer finishes by itself.

Over HTTP, `POST /v1/stop` and `POST /v1/restart` wait for the running requests, and with `{"now": true}` they do not. Web pages other than
the server's own are refused, as for loading a model.

## Making room in RAM

On Windows, **Free up…** in the web UI's **RAM** row moves the memory of the other open programs to the page file. Use it before you load a
model that needs almost all of the RAM. The programs, and a model that is already loaded, answer slowly at first, and Windows forgets the
model files it had cached, so the next load reads them from the SSD.

It runs [RAMMap](https://learn.microsoft.com/en-us/sysinternals/downloads/rammap) from Microsoft (Empty Working Sets, System Working Sets,
Modified Page List and Standby List). If RAMMap is not on the PC, the page offers to download it from Microsoft and checks its signature.
Windows asks once for administrator rights, so the button works only in a browser on the PC that the server runs on, for the person signed in
there, and only while no request runs. The **i** beside it shows the size of the page file and how to set it. Half of the installed RAM, as
a fixed size on the fastest SSD, is a good start.

Linux needs no such tool for most cases: it swaps idle programs out while the engine allocates, if there is enough swap. The engine sizes
its expert tiers by the RAM that is available at its start, though. To make room before that, ask the kernel (5.19 or newer, cgroup v2):

```bash
echo 8G | sudo tee /sys/fs/cgroup/user.slice/memory.reclaim
```

Dropping the page cache does not help, because cached files already count as available.

## Memory floors

QwAda refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib 0` leaves no extra VRAM free after the engine's own allocations. The auto expert cache still budgets allocations made after sizing. Nonzero values below 256 MiB on Windows and WSL2 (128 MiB on Linux) are refused; a shared GPU with less free VRAM can page memory and stall requests.
- A negative `--vram-reserve-mib` (Windows, one GPU) sizes the expert cache that many MiB past the free VRAM the driver
  reports, which Windows keeps below what the card has. The start log then gives the card's own free VRAM
  (`N MiB free on the card`, a warning below 320 MiB) and the other programs that hold memory on it. What is left is small,
  so another program's allocation moves engine memory to system RAM ([other programs on the GPU](#other-programs-on-the-gpu---exclusive-cuda)).
- On a single GPU with elastic KV, the engine sets a shared limit for expert slots and growing KV pools at startup.
  It includes native MTP and the DMTP prefix. Fixed draft weights and buffers are already allocated when the limit is set.
  The limit includes spare CUDA memory above the larger of 512 MiB and the requested reserve. A negative reserve applies
  only to initial sizing. During growth the engine checks the card's free memory when available and leaves 128 MiB
  with a negative reserve. Other programs can still consume this space.
- When elastic KV grows into the expert cache, it reuses matching physical GPU pages from the cache tail.
  As KV shrinks, those pages can back expert slots again. The engine returns unused pages to the driver after each resize.
  When every expert slot is already backed, a shorter conversation leaves its slot's unused cells in VRAM until the engine
  has been idle for a second or another conversation needs the room.
- If allocating or mapping KV pages runs out of memory, the engine can release more expert slots and retry once.
  If there is still too little room, it declines the prompt or ends the reply. A DMTP prefix that exceeds its share
  falls back to native MTP. Changing expert placement can change rounding and the generated tokens.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. The engine allocates its host buffers
  first, or holds their RAM when it page-locks them later; the expert tiers then take the free RAM less the reserve and less
  the driver's tracking of the pages they pin (`RAM floor ...` in the start log). When some experts stay in the file, the
  tiers also leave the OS file cache they are read through a floor: one prompt chunk's file reads and two layers' share of
  those experts, at least 4 GiB. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return. A running request stops with an error only when RAM is critical (under 1 GiB free, or below the reserve under
  memory pressure). `--ram-reserve-mib 0` turns the guard off.
- Experts on the SSD give one warning, the same for every model: `N experts on SSD (X GiB) · free X GiB RAM`. The console
  repeats it and the stats page turns its Experts block amber.
- The disk tier keeps its floor a GiB above the reserve.
- `--resident-budget-gib` that would leave less than the floor is refused with the largest safe value.

## Other programs on the GPU: `--exclusive-cuda`

On Windows, a program that allocates on the engine's card when the card is full makes the driver move engine memory to system
RAM. The memory stays there, and requests run slower until the engine restarts; the log says `the driver moved N MiB of engine
memory to system RAM` and names the program that grew. The engine's budget leaves other programs some room on the card at a
reserve of 0 or more; a negative reserve uses most of it.

`--exclusive-cuda` hides the engine's GPUs from CUDA programs that start while it runs, such as another inference server or PyTorch.
Once the engine has started CUDA, it adds its cards to the NVIDIA driver's global "CUDA - GPUs" setting, and it takes them out when
it ends or [sleeps](#sleep---idle-sleep). Those programs see no GPU and run on the CPU or fail. Programs already running keep their GPU. Graphics programs (games,
browsers, the desktop) and CUDA programs in WSL2 or Docker containers do not read the setting. A vision sidecar on the same GPU must
start before the engine. Windows only.

The web UI's **Exclusive CUDA** panel shows whether the engine has the GPU reserved. **Give back** and **Reserve** change that between
requests until the server restarts, or for good once [saved](#settings-in-the-web-ui); over HTTP, `POST /v1/gpu` takes `{"reserve": false}`.

An engine that crashes leaves its cards hidden. The server gives them back within seconds and the panel says so. When the server ended too,
run `bin/qwada release-gpu`, which prints what it gave back; the next engine start does the same. By hand: NVIDIA Control Panel > Manage
3D settings > CUDA - GPUs.

## Vision: `--vision`

The server accepts images and, on the Qwen models, [videos](configuration/video.md) with vision enabled. This section describes the Qwen models;
Mistral 5 Nano takes `dynamic` only ([its images](models/mistral5-nano.md#images)).

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in a model entry). The encoder is QwAda's own. The GPU modes give
bitwise identical embeddings and `cpu` differs from them by rounding. All of them read the projector in
place from the model file's `vision/mmproj` section. The text can still
differ between modes: the sidecar's VRAM cost shrinks the expert cache, and which experts run on the GPU or the CPU shifts the
last bits of the logits, so a greedy answer can fork after some tokens (`dynamic` does the same with a different cache size).

| Mode | Encoder runs | VRAM cost |
| --- | --- | --- |
| `off` | none | none |
| GPU number | sidecar `bin/qwada-vision` on that card | about 1.5 GiB of its expert cache |
| `dynamic` | inside the engine, on the main GPU | none at rest (0.85 GiB pinned RAM) |
| `cpu` | sidecar on the CPU | none |

`dynamic` borrows the cache's last slots per image and refills them, most of them while the encoder's later layers still run, so
the cache is identical after. Replies in progress go on between the encoder's layers. Which images a request may name: [image sources](configuration/image-sources.md). An image may not sit in a system prompt.
