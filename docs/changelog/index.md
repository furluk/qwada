# Changelog

[简体中文](../zh/changelog/index.md)

Releases appear newest first. QwAda inherits Basalt's release history and Adamant's Ada port. A minor release adds a model or another large change. A patch release brings fixes and smaller features and may rename or remove flags. Check each release's Upgrading section for changes to config files. Each release has an annotated `vX.Y.Z` tag and a GitHub Release. Build from source or package a built tree using the [build guide](../building.md) and [release archive instructions](../platforms.md#release-archives).

| Release | Date | Summary |
| --- | --- | --- |
| [0.3.2](0.3.2.md) | 2026-11-08 | A faster clean build, `tools/package_release.py` for Linux and Windows x64 archives, an install that finds its files beside `bin/`, a RAM tier that keeps the file cache its floor, Q6_K short-row and AVX-512 exact-row kernels. |
| [0.3.1](0.3.1.md) | 2026-11-08 | Experts on the SSD are said in the log, the console and the stats page; drafting in every slot; a shared peer-card prompt path; faster decode kernels; new packs; one RAM reserve and guard for every model (`--ram-reserve-mib`); default context 8,192. |
| [0.3.0](0.3.0.md) | 2026-11-05 | A model adapter registry, a router that swaps between configured entries, and the config file's v2 shape. |
| [0.2.1](0.2.1.md) | 2026-11-03 | Image sources follow where a request comes from, quality measured against a BF16 reference, an NVFP4 pack with Q8_0 dense projections. |
| [0.2.0](0.2.0.md) | 2026-11-01 | `.basalt` format version 2, about 13% faster cold decode, opt-in lossy routing flags, a thinking-loop safeguard. |
| [0.1.0](0.1.0.md) | 2026-10-29 | First tagged release: the engine as it stands, and the changes since 2026-10-15. |
