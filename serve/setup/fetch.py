"""Downloads files of a Hugging Face repository: python -m serve.setup.fetch REPO DIRECTORY FILE..."""
import sys

from huggingface_hub import hf_hub_download


def main(repo: str, folder: str, *files: str) -> None:
    for name in files:
        print(f"{repo}: {name}", flush=True)
        hf_hub_download(repo, name, local_dir=folder)          # goes on where an interrupted one stopped


if __name__ == "__main__":
    main(*sys.argv[1:])
