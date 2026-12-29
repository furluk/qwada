# Setup

[简体中文](zh/setup.md)

`qwada setup` writes a config file that fits your machine. It shows what the settings take in RAM and VRAM, downloads the model and can
tune the engine for your hardware. It needs a [built engine](installation.md) and the
[Python dependencies](../README.md#install-python-dependencies).

```sh
bin/qwada setup
```

A page opens in the browser. It runs on this machine only, until you press Ctrl+C in the terminal.

1. **Models:** choose one or more. The server keeps one loaded at a time.
2. **Slots and tokens:** how many requests run at once, the longest conversation each can hold (Flash-Next up to 256K tokens, the others
   up to 1M) and the most tokens one image can take.
3. **What it takes:** RAM and VRAM by use, for a loaded model. A setup that does not fit is marked, with the amount that is missing.
4. **Finish:** writes the file, downloads what is missing and shows the command that serves it.

Settings left on **Automatic** depend on the free RAM. The n-gram table goes to RAM when it fits beside an 8 GiB conversation
cache with 4 GiB to spare; otherwise it stays on the SSD and the cache takes up to 8 GiB of what is left. **Advanced** has the conversation cache, idle sleep, the port, the
address and the host names.

## Existing files

Choose an existing config file with **Browse**, or enter its path, to change it. Settings that the page does not show stay as they are,
and the old file is kept beside the new one as `.bak`. The default file is `qwada_local.json` in QwAda's folder.

## Downloads

| Model | Download | Then |
| --- | --- | --- |
| Qwen3.8-Flash-Next | 91 GiB | ready |
| Qwen4-35B-A3B | 33 GiB, and 0.7 GiB for the DFlash2 drafter | builds the 32 GiB pack |
| Mistral 5 Nano | 55 GiB | ready |

A stopped download continues where it was. Files go to `models/` unless you choose another folder.

## Tuning

**Tune for this machine** runs the [config tuner](probe.md#tune-a-serving-config) on each Qwen model and writes its picks into the file. It
takes about 10 minutes a model and needs the GPU to itself. Mistral 5 Nano has no tuning commands and is skipped.

## Exclusive CUDA on Windows

When another program allocates on a full card, Windows moves some of the engine's memory from the card to system RAM. It stays there, and
replies are much slower until the engine restarts. **Exclusive CUDA** hides the card from CUDA programs that start while the engine runs,
so they cannot cause this. Games, browsers, WSL2 and containers still see the card. Keep them closed, or connect the monitor to another
graphics card. [How it works and how to undo it](running.md#other-programs-on-the-gpu---exclusive-cuda)

## In the terminal

With any setting on the command line, setup works without the page:

```sh
bin/qwada setup --model qwen4-35b-a3b --slots 2 --context 262144 --download --tune
bin/qwada setup --config example_tuned_qwada_config.json --idle-sleep 600 --dry-run
```

`--dry-run` prints the plan and the config and changes nothing. `bin/qwada setup --help` lists every option.

To change settings while the server runs, use its [web UI](running.md#settings-in-the-web-ui).
