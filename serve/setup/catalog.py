"""The packs setup offers: where each comes from and what it holds in RAM and VRAM."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

GIB = 1 << 30


@dataclass(frozen=True)
class Download:
    """Files of one Hugging Face repository, kept under `folder` of the models directory."""
    repo: str
    files: tuple[str, ...]
    size: int
    folder: str = ""


@dataclass(frozen=True)
class Drafter:
    """A drafter that is not in the pack."""
    key: str
    title: str
    download: Download


@dataclass(frozen=True)
class Model:
    key: str                                # the alias the config gives it
    title: str
    file: str
    size: int
    max_context: int
    experts: float                          # GiB of RAM: every expert
    buffers: float                          # GiB of RAM: the rest of a loaded engine and the server
    slot: float                             # GiB of RAM: what each parallel slot adds
    vram: float                             # GiB on the card besides experts and K/V
    cell: dict[str, int]                    # bytes of K/V a token takes, for each `kv`
    download: Download
    table: float = 0                        # GiB: the n-gram table (`ple-io ram`)
    cpu_copy: float = 0                     # GiB: a second copy for the CPU, made when it fits
    image_ram: float = 0                    # GiB: the image encoder's weights
    image_tokens: int = 16384               # the most one image can take
    video: bool = True
    mirror: bool = True                     # takes `expert-mirror`; else the experts must all fit in RAM
    tunes: bool = True                      # tools/tune.py has commands for it
    kv: str = "int8"
    build: tuple[tuple[str, ...], ...] = () # commands that make the pack from the download
    build_size: int = 0                     # bytes those fetch beside `download`
    drafters: tuple[Drafter, ...] = field(default=())


_QWEN4_GGUF = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{}-of-00002.gguf"

MODELS = {m.key: m for m in (
    Model(
        key="qwen3.8-flash-next", title="Qwen3.8-Flash-Next", file="Qwen3.8-FN-UD-IQ4_XS.basalt", size=97_645_345_884,
        max_context=262144, experts=56.2, table=26.0, image_ram=0.9, buffers=4.8, slot=0.9, vram=6.5,
        cell={"int8": 12672, "fp16": 24576, "q4_0": 6912, "k8v4": 9792},
        download=Download("jesdga/Qwen3.8-Flash-Next-Basalt", ("Qwen3.8-FN-UD-IQ4_XS.basalt",), 97_645_345_884)),
    Model(
        key="qwen4-35b-a3b", title="Qwen4-35B-A3B", file="Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt", size=33_870_962_372,
        max_context=1048576, experts=16.3, table=10.7, image_ram=0.9, buffers=3.2, slot=0.6, vram=4.1,
        cell={"int8": 10560, "fp16": 20480, "q4_0": 5760, "k8v4": 8160},
        download=Download("unsloth/Qwen4-35B-A3B-GGUF",
                          (_QWEN4_GGUF.format(1), _QWEN4_GGUF.format(2), "mmproj-BF16.gguf"), 32_939_362_848, "qwen4-gguf"),
        build=(("tools/convert/mtp_fetch.py", "fetch", "--model", "qwen4-35b-a3b", "--part", "form", "--out", "{models}/qwen4-form"),
               ("tools/convert/mtp_fetch.py", "fetch", "--model", "qwen4-35b-a3b", "--part", "mtp", "--out", "{models}/qwen4-mtp"),
               ("tools/convert/convert.py", "--gguf", "{models}/qwen4-gguf/" + _QWEN4_GGUF.format(1),
                "--mmproj", "{models}/qwen4-gguf/mmproj-BF16.gguf", "--form-source", "{models}/qwen4-form",
                "--mtp-source", "{models}/qwen4-mtp", "--out", "{out}")),
        build_size=2_500_000_000,
        drafters=(Drafter("dflash2", "DFlash2", Download("RadixArk/Qwen4-35B-A3B-Dflash2", ("config.json", "model.safetensors"),
                                                         790_328_424, "qwen4-dflash2")),)),
    Model(
        key="mistral-5-nano", title="Mistral 5 Nano", file="Mistral-5-Nano-Preview-MXFP4.basalt", size=59_214_119_810,
        max_context=1048576, experts=46.2, cpu_copy=22.3, image_ram=3.1, buffers=2.9, slot=0.5, vram=6.0,
        cell={"fp8": 5248, "int8": 5248}, kv="fp8", image_tokens=3080, video=False, mirror=False, tunes=False,
        download=Download("jesdga/Mistral-5-Nano-Basalt", ("Mistral-5-Nano-Preview-MXFP4.basalt",), 59_214_119_810)),
)}


def missing(file: str, drafter: bool = False) -> str:
    """What to say about a model file or drafter folder that is not there."""
    known = any(Path(file).name in ((d.download.folder for d in m.drafters) if drafter else (m.file,)) for m in MODELS.values())
    return f"the {'drafter' if drafter else 'model'} is missing{': qwada setup --config FILE --download gets it' if known else ''}"


def find_pack(model: Model, folder: Path) -> Path | None:
    """The model's pack in `folder` or one directory below it; None when it is not there."""
    return next((p for p in (folder / model.file, *sorted(folder.glob(f"*/{model.file}"))) if p.is_file()), None)


def find_drafter(drafter: Drafter, folder: Path) -> Path | None:
    """The drafter's directory under `folder`, when all of its files are there."""
    path = folder / drafter.download.folder
    return path if all((path / f).is_file() for f in drafter.download.files) else None
