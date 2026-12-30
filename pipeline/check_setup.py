"""Is everything there that predict_he.py needs? Run it where there is internet (login node), no GPU needed.

    python pipeline/check_setup.py --weights <folder>               # only looks, checksums included
    python pipeline/check_setup.py --weights <folder> --download    # gets the missing weights of CytoFormer, NuLite and IGNITE (5 GB)

The folder is the one for predict_he.py --weights (files: see weights.py). Without --weights: the Hugging Face cache and data/ignite.

CytoFormer needs an account that has access to the model: `hf auth login` once, or HF_TOKEN.
"""

import argparse
import hashlib
import importlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from weights import FILES, HUB, IGNITE_MD5, IGNITE_ZIP, missing

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "torchvision", "timm", "lazyslide_models", "transformers", "openslide", "cv2", "scipy", "shapely", "pandas", "huggingface_hub"]


def damaged(path, checksum, kind="sha256"):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, kind).hexdigest() != checksum


def download(name, folder, files):
    """Everything is loaded into a temporary folder next to the others, checked, and only then gets its final name."""
    temporary = folder / ".check_setup_download"
    temporary.mkdir(parents=True, exist_ok=True)
    print(f"downloading {name}", flush=True)
    if name in HUB:
        from huggingface_hub import hf_hub_download
        repo, file, revision = HUB[name]
        found = {files[0]: Path(hf_hub_download(repo, file, revision=revision, local_dir=temporary))}
    else:
        archive = temporary / "models.zip"
        with urllib.request.urlopen(IGNITE_ZIP) as source, open(archive, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 20)
        if damaged(archive, IGNITE_MD5, "md5"):
            raise ValueError("models.zip arrived damaged (wrong checksum), run it again")
        with zipfile.ZipFile(archive) as z:
            found = {file: Path(z.extract(file.removeprefix("ignite/"), temporary)) for file in files}
    for file, path in found.items():
        if damaged(path, FILES[file]):
            path.unlink()  # or the next run would take it for finished
            raise ValueError(f"{file} arrived damaged (wrong checksum), run it again")
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        path.replace(folder / file)
    shutil.rmtree(temporary)


def explain(name, error):
    if name in HUB and getattr(getattr(error, "response", None), "status_code", None) in (401, 403):
        return f"no access. Request it on https://huggingface.co/{HUB[name][0]}, then run `hf auth login` or set HF_TOKEN ({type(error).__name__})"
    return f"{type(error).__name__}: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, help="folder with the weights of all three models")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    problems = []

    def report(name, error=None):
        print(f"{'problem' if error else 'ok':8}{name}" + (f": {error}" if error else ""), flush=True)
        if error:
            problems.append(name)

    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            report(f"{name} {getattr(module, '__version__', '')}")
        except Exception as error:
            report(name, f"{type(error).__name__}: {error}")

    folder = args.weights or ROOT / "data"
    for name in (*HUB, "ignite"):
        try:
            if name in HUB and not args.weights:
                from huggingface_hub import hf_hub_download
                repo, file, revision = HUB[name]
                hf_hub_download(repo, file, revision=revision, local_files_only=not args.download)
                report(f"weights {name}")
                continue
            todo = [file for file in missing(folder) if file.startswith(f"{name}/")]
            if args.download and todo:
                download(name, folder, todo)
        except Exception as error:  # go on with the other models
            report(f"weights {name}", explain(name, error) if args.download else f"{type(error).__name__} (run with --download on the login node)")
            continue
        for file, checksum in FILES.items():
            if file.startswith(f"{name}/"):
                path = folder / file
                report(f"weights {file}", "not there, run with --download" if not path.is_file()
                       else f"damaged (wrong checksum), delete {path} and run with --download" if damaged(path, checksum) else None)
    sys.exit(f"{len(problems)} problems" if problems else 0)


if __name__ == "__main__":
    main()
