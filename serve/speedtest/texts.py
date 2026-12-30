"""What the speed test's prompts are made of. Every prompt starts at another place, so none finds an earlier one's K/V."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sysconfig
import zipfile
from dataclasses import dataclass
from pathlib import Path

from serve.speedtest import store

# WikiText-2: English Wikipedia articles, CC BY-SA, Merity et al. 2016 (arXiv 1609.07843)
WIKI_REPO, WIKI_FILE = "ggml-org/ci", "wikitext-2-raw-v1.zip"
WIKI_REVISION = "927b3642933080f1b0e811e2f916e14c292992f9"
WIKI_SHA256 = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
WIKI_BYTES = 4_721_645
OWN_MAX = 32 << 20
OWN_NAME = re.compile(r"[\w][\w .()+-]{0,99}")


@dataclass(frozen=True)
class Kind:
    title: str
    about: str
    first: str                              # what the first message asks for after the text
    second: str
    reply: int = 1200                       # tokens of each reply
    answer_only: bool = True                # the speed is the answer's, without thinking


KINDS = {
    "prose": Kind("Prose", "Wikipedia articles, then an essay about them",
                  "Write a detailed essay of at least 1500 words about the most interesting subjects in the text above.",
                  "Now write another essay of at least 1500 words about a different subject from the text.", 512, False),
    "code": Kind("Code", "Python's standard library, then a new module and unit tests",
                 "Write a new, complete Python module of at least 400 lines that offers a useful tool built on the code above. Answer with the code only.",
                 "Now write a complete unittest module of at least 400 lines for a different part of the code above. Answer with the code only."),
    "json": Kind("JSON", "Records with a title, author, tags and summary, then new ones",
                 "Write 60 new records in the same format, about other subjects, as a JSON array. Answer with the JSON only.",
                 "Now write 60 more new records in the same format, about computers and the sea. Answer with the JSON only."),
    "pattern": Kind("JSON, fixed pattern", "The same records, then objects whose every value follows a rule",
                    'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" '
                    '(cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].',
                    "Now output the next 200 objects in the same way, with the ids 201..400."),
    "own": Kind("Your own text", "A text file, then an essay about it",
                "Write a detailed text of at least 1500 words about the content above.",
                "Now write another text of at least 1500 words about a different part of the content.", 512, False),
}

WORDS = """ancient anchor autumn balance barrier basket beacon border branch bridge bright bronze canyon carbon castle ceramic channel
circuit coastal compass copper corner cotton crystal current danger desert digital distant double eastern echo electric engine evening
fabric factory famous feather filter forest fossil fragile frozen garden gentle glacier golden granite harbor hidden hollow horizon
island journey kernel ladder lantern letter library linear liquid lunar machine marble market meadow memory mineral mirror modern
mountain narrow network northern ocean orbit orchard organic paper pattern pepper planet plastic pocket polar portrait powder prairie
printer quarter quiet radio railway random rapid remote ribbon river rocket rural saddle sailor sample sandstone satellite season
secret sensor shadow signal silent silver simple solar southern spiral spring stable station steady stone storm stream summer sunken
surface symbol talent temple terrace thread thunder timber tower tropical tunnel uneven urban valley velvet village violet visible
volcano voyage wagon walnut weather western whisper willow window winter wooden yellow""".split()
NAMES = """Aiko Amara Anders Beatriz Carlos Chiara Daan Elif Emil Fatima Goran Hana Ines Ivan Jonas Kamal Leila Lucia Marek Mei Nadia Noah
Olga Omar Paula Priya Rafael Rosa Samir Sofia Tariq Tessa Viktor Yara Zofia Abe Berg Costa Diaz Evans Fischer Garcia Haddad Ito Jensen Kaya
Khan Kowalski Lopez Meyer Moreau Nakamura Novak Okafor Olsen Patel Rossi Santos Silva Tanaka Weber Yilmaz""".split()
SENTENCES = ("The {0} {1} was built beside the {2} and is still in use today.", "A short study of the {0} {1}, with maps of the {2} from two centuries.",
             "Notes on how a {0} {1} changes when the {2} around it moves.", "Three {0} projects that began with a {1} and ended at a {2}.",
             "Why the {0} {1} became more common than the {2}, told by the people who made it.")


def wiki_file() -> Path:
    return store.root() / "texts" / WIKI_FILE


def own_folder() -> Path:
    return store.root() / "texts" / "own"


def own_file(name: str) -> Path:
    if not OWN_NAME.fullmatch(name or ""):
        raise ValueError(f"{name!r}: not a text's name")
    return own_folder() / name


def own_texts() -> list[str]:
    folder = own_folder()
    return sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


def keep_own(name: str, text: str) -> str:
    """Keeps a text for this test and later ones; its name."""
    name = re.sub(r"[^\w .()+-]", "_", Path(name.replace("\\", "/")).name).lstrip(" .()+-")[:100] or "text.txt"
    if len(text.strip()) < 1000:
        raise ValueError("the text needs at least 1,000 characters")
    if len(data := text.encode()) > OWN_MAX:
        raise ValueError(f"the text is larger than {OWN_MAX >> 20} MiB")
    own_folder().mkdir(parents=True, exist_ok=True)
    own_file(name).write_bytes(data)
    return name


def download() -> Path:
    """The Wikipedia text from Hugging Face, checked before it is kept."""
    from huggingface_hub import hf_hub_download
    got = Path(hf_hub_download(WIKI_REPO, WIKI_FILE, repo_type="dataset", revision=WIKI_REVISION, local_dir=wiki_file().parent))
    if hashlib.sha256(got.read_bytes()).hexdigest() != WIKI_SHA256:
        got.unlink()
        raise ValueError(f"{WIKI_FILE}: the download is not the expected file")
    return got


def _wiki() -> str:
    try:
        with zipfile.ZipFile(wiki_file()) as z:
            text = z.read("wikitext-2-raw/wiki.train.raw").decode()
    except FileNotFoundError:
        raise ValueError("the Wikipedia text is not downloaded yet") from None
    return text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")


def _library() -> str:
    lib = Path(sysconfig.get_path("stdlib"))
    files = sorted(p for part in (".", "asyncio", "email") for p in (lib / part).glob("*.py") if p.stat().st_size > 8000)
    if not files:
        raise ValueError("this Python has no source files of its standard library")
    return "\n\n".join(f"# {p.name}\n{p.read_text(encoding='utf-8', errors='replace')}" for p in files)


class Texts:
    """Pieces of the texts, each from another place than those before."""

    def __init__(self, own: str | None = None):
        self.own, self.taken, self.whole = own, 0, {}

    def _source(self, kind: str) -> str:
        if kind not in self.whole:
            self.whole[kind] = _wiki() if kind == "prose" else _library() if kind == "code" else own_file(self.own).read_text("utf-8", "replace")
        return self.whole[kind]

    def piece(self, kind: str, size: int) -> str:
        """`size` characters."""
        self.taken += 1
        if kind in ("json", "pattern"):
            return _records(self.taken, size)
        text = self._source(kind)
        at = self.taken * (len(text) * 5 // 17 + 977) % len(text)
        out = text[at:at + size]
        while len(out) < size:                          # around the end
            out += text[:size - len(out)]
        return out


def _records(seed: int, size: int) -> str:
    r = random.Random(seed)
    out, have, i = [], 0, r.randrange(10000, 90000)
    while have < size:
        i += r.randrange(1, 9)
        out.append(json.dumps({
            "id": i, "title": " ".join(r.sample(WORDS, 3)).capitalize(),
            "author": {"name": f"{r.choice(NAMES)} {r.choice(NAMES)}", "country": r.choice(["CH", "DE", "JP", "US", "BR", "IN", "KE"])},
            "created": f"20{r.randrange(10, 26)}-{r.randrange(1, 13):02d}-{r.randrange(1, 29):02d}T{r.randrange(24):02d}:{r.randrange(60):02d}:00Z",
            "tags": r.sample(WORDS, r.randrange(2, 5)), "rating": round(r.uniform(1, 5), 1), "views": r.randrange(50, 90000),
            "published": r.random() < .7, "summary": r.choice(SENTENCES).format(*r.sample(WORDS, 3))}, indent=2))
        have += len(out[-1]) + 3
    return ("[\n" + ",\n".join(out) + "\n]")[:size]
