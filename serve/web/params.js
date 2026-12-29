"use strict";
// What the settings are called and what they do, for the settings dialog and the setup page: name: [label, unit or short note, explanation].
const PARAMS = {
  slots: ["Slots", "", "How many requests the model works on at the same time; more wait their turn. Several at once get more done in total, but each reply is slower than it would be alone. Every slot takes memory."],
  context: ["Tokens per slot", "", "The longest conversation a slot can hold: everything sent plus the answer. Long conversations take video memory that the model otherwise uses to be faster."],
  image_tokens: ["Tokens per image", "", "How finely the model sees an image. With more tokens it can read small text and see details, but reading takes longer and uses up more of the conversation's room."],
  video_tokens: ["Tokens per video", "", "The most that one video may take. With more, long videos keep more frames or sharper ones, and reading takes longer."],
  table_in_ram: ["n-gram table", "", "A large lookup table that belongs to the model. In RAM, long prompts are read faster. On the SSD the RAM stays free, and replies are nearly as fast."],
  drafter: ["Drafter", "", "A small helper model guesses the next few tokens and the main model checks them. Good guesses make replies faster; the quality stays the same, because wrong guesses are thrown away. MTP is part of the model file."],
  kv: ["K/V format", "", "How exactly the model stores its memory of a conversation, the K/V cache. The engine is optimized for int8: its fastest attention code runs with it, it needs about half the space of fp16 and comes very close in quality. fp16 is the most exact. q4_0 and k8v4 are smaller still and lose a little more."],
  kv_ram_mib: ["RAM for long conversations", "MiB", "When conversations need more video memory than there is, parts of them move to this RAM. All slots share it. When it is full as well, new requests wait until another one ends."],

  temperature: ["Temperature", "", "How freely the model picks its words. 0 always takes the likeliest token, which suits code and facts. Around 1 gives more varied text; much higher becomes erratic."],
  top_p: ["Top-p", "", "Leaves only the likeliest tokens to choose from, up to this total probability. With 0.9 the unlikeliest tenth is cut off. 1 turns it off."],
  top_k: ["Top-k", "", "Leaves only this many of the likeliest tokens to choose from. 0 turns it off."],
  min_p: ["Min-p", "", "Drops tokens that are much less likely than the best one. With 0.05, a token needs at least 5% of the best one's probability. 0 turns it off."],
  repetition_penalty: ["Repetition penalty", "", "Makes tokens less likely that appeared in the last 64, by this factor. Around 1.05 helps a model that repeats itself; higher values hurt code, which repeats a lot by nature. 1 turns it off."],
  presence_penalty: ["Presence penalty", "", "Makes every token that appeared in the last 64 less likely, by the same amount however often it was there. Leads to new words and topics. 0 turns it off."],
  frequency_penalty: ["Frequency penalty", "", "Makes tokens from the last 64 less likely the more often they appeared there, so that no word piles up. 0 turns it off."],
  max_tokens: ["Tokens per answer", "", "Where an answer is cut off, thinking included. 0 lets it run to the end of the conversation's room."],
  reasoning_budget_tokens: ["Tokens for thinking", "", "How long the model may think before it has to start its answer. 0 sets no limit."],
  thinking_loop_tokens: ["Stop repeated thinking after", "Tokens, 0: never", "Now and then a model gets stuck while thinking and writes the same token over and over. After this many in a row, the thinking ends and the answer starts."],
  fit_max_tokens: ["Shorten answers to fit", "", "Some programs ask for longer answers than the conversation has room for. With this on, the answer gets the room that is left. With it off, the server refuses such a request with an error."],

  idle_sleep: ["Sleep when idle for", "Minutes, 0: never", "After this long without a request, the model gives its video memory to other programs and keeps the rest in RAM. The next request wakes it, which takes a few seconds."],
  idle_unload: ["Unload when idle for", "Minutes, 0: never", "After this long without a request, the model leaves the memory completely. The next request has to load it again, which can take a minute or longer."],
  exclusive_cuda: ["Exclusive CUDA", "", "Hides the graphics card from CUDA programs that start while the engine runs, such as PyTorch or another AI server. When a program allocates on a full card, Windows moves some of the engine's memory to RAM. It stays there, and replies are much slower until the engine restarts. Games, browsers, WSL2 and Docker still see the card: keep them closed, or connect the monitor to another graphics card. The engine changes the NVIDIA driver's global \"CUDA - GPUs\" setting and puts it back when it ends or sleeps."],
  cache_ram_mib: ["RAM for idle conversations", "MiB", "Keeps conversations ready that nobody is writing in right now. When you return to one, the model continues at once instead of reading it all again."],
  cache_disk_mib: ["Disk for idle conversations", "MiB", "Conversations that no longer fit in the RAM go to the SSD. Returning to one is still much faster than reading it again, and they survive a restart of the server."],
  cache_slots: ["Idle conversations in RAM", "", "How many idle conversations stay in the RAM at most, even if there is room for more. When another one comes, the one unused for longest leaves the RAM; long ones go to the SSD if there is space set aside for them."],
  ram_reserve_mib: ["RAM left to other programs", "MiB", "RAM the engine leaves free, so that the system and other programs keep running smoothly. When it runs short, the engine removes idle conversations and may end replies. 0 turns this protection off, and the computer can then freeze."],
  vram_reserve_mib: ["VRAM left to other programs", "MiB", "Video memory the engine does not use. With less, more of the model fits on the card and replies are faster. If other programs then need more than is left, Windows moves some of the engine's memory to RAM and replies become much slower. Values below 0 are for a card that nothing else uses."],

  gpu: ["GPU", "", "The graphics card the model runs on. With all cards, the first does most of the work and the others hold more of the model."],
  port: ["Port", "", "The number after the colon in the server's address. Change it if another program already uses this one."],
  host: ["Listen on", "", "Who can reach the server. On the whole network, every device in it can use the model, so set a key with --api-key when you start the server."],
  allowed_host: ["Other host names", "Separated by commas", "Names that programs use for this computer, such as host.docker.internal:8080 from Docker. The server refuses names it does not know, to keep web pages from reaching it by a trick."],
  lazy: ["Load the model on demand", "", "The server starts without a model, and the first request loads it. Until then the graphics card and the RAM stay free, but that first answer can take a minute or longer."],

  local_tool_review: ["Local tool review", "", "Before an agent such as Claude Code runs a command, the model on this server checks it and marks what looks dangerous. It needs PermiVox, and it can miss dangerous commands or stop harmless ones. Do not rely on it for projects you do not trust."],
  permivox_backend: ["Reviewer", "", "Embedded learns from your decisions and keeps them on this computer. Classic judges each command on its own and remembers nothing. Automatic follows PermiVox's own environment settings."],
  permivox_dashboard: ["Dashboard", "", "Starts PermiVox's own page on this computer, where you see its suggestions and change its rules. Open it from here or from the top of this page. It keeps running when the server ends."],
};
