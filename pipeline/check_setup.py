"""Is everything there that predict_he.py needs? Run it where there is internet (login node), no GPU needed.

    python pipeline/check_setup.py --weights <folder>               # only looks, checksums included
    python pipeline/check_setup.py --weights <folder> --download    # gets the missing weights of CytoFormer, NuLite and IGNITE (5 GB)

The folder is the one for predict_he.py --weights (files: see weights.py). Without --weights: the Hugging Face cache and data/ignite.

CytoFormer needs an account that has access to the model: `hf auth login` once, or HF_TOKEN.
The first download that fails ends the run. What is already loaded is kept, and the next run continues there.
"""

import argparse
import hashlib
import importlib
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from weights import FILES, HUB, IGNITE_MD5, IGNITE_ZIP, missing

os.environ["HF_HUB_DISABLE_XET"] = "1"  # hf_xet cannot continue a download; huggingface_hub reads this when it is imported
ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "torchvision", "timm", "lazyslide_models", "transformers", "openslide", "cv2", "scipy", "shapely", "pandas", "huggingface_hub"]


def damaged(path, checksum, kind="sha256"):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, kind).hexdigest() != checksum


def load_hub(name, folder=None):
    """CytoFormer or NuLite, into the folder or into the Hugging Face cache. huggingface_hub continues a kept part itself."""
    from httpx import TransportError
    from huggingface_hub import constants, get_hf_file_metadata, hf_hub_download, hf_hub_url
    repo, file, revision = HUB[name]
    if constants.HF_HUB_OFFLINE:
        raise ValueError("HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set, so nothing is loaded from Hugging Face. Unset it and run again")
    try:
        size = get_hf_file_metadata(hf_hub_url(repo, file, revision=revision)).size  # without internet hf_hub_download tries for minutes, this does not
        for part in Path(folder or constants.HF_HUB_CACHE).rglob(f"*{FILES[f'{name}/{Path(file).name}']}.incomplete"):
            if part.stat().st_size > size:  # a server sent the whole file instead of the rest
                part.unlink()
        return Path(hf_hub_download(repo, file, revision=revision, local_dir=folder))
    except TransportError as error:
        raise ConnectionError(f"{type(error).__name__} {error}") from error


def load_ignite(archive):
    """Loads what is missing of models.zip."""
    kept = archive.stat().st_size if archive.exists() else 0
    request = urllib.request.Request(IGNITE_ZIP, headers={"Range": f"bytes={kept}-"} if kept else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as source, open(archive, "ab" if source.status == 206 else "wb") as target:  # 200: the whole file
            shutil.copyfileobj(source, target, 1 << 20)
            if source.length:
                raise ConnectionError(f"{source.length} bytes are missing")
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416: nothing is missing
            raise
    if damaged(archive, IGNITE_MD5, "md5"):
        archive.unlink()
        raise ValueError("models.zip arrived damaged (wrong checksum) and was deleted, run it again")


def download(name, folder, files):
    """Everything is loaded into a temporary folder in the one of the model, checked, and only then gets its final name."""
    temporary = folder / name / ".check_setup_download"
    temporary.mkdir(parents=True, exist_ok=True)
    print(f"downloading {name}", flush=True)
    if name in HUB:
        found = {files[0]: load_hub(name, temporary)}
    else:
        archive = temporary / "models.zip"
        load_ignite(archive)
        with zipfile.ZipFile(archive) as z:
            found = {file: Path(z.extract(file.removeprefix("ignite/"), temporary)) for file in files}
    for file, path in found.items():
        if damaged(path, FILES[file]):
            path.unlink()  # or the next run would take it for finished
            raise ValueError(f"{file} arrived damaged (wrong checksum) and was deleted, run it again")
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        path.replace(folder / file)
    shutil.rmtree(temporary)


def explain(name, error):
    if name in HUB and getattr(getattr(error, "response", None), "status_code", None) in (401, 403):
        return f"no access. Request it on https://huggingface.co/{HUB[name][0]}, then run `hf auth login` or set HF_TOKEN ({type(error).__name__})"
    if isinstance(error, (urllib.error.URLError, ConnectionError, TimeoutError)) and not isinstance(error, urllib.error.HTTPError):
        return f"no internet, or the server does not answer. Run it again with internet, what is already loaded is kept ({error or type(error).__name__})"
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
                from huggingface_hub import hf_hub_download, try_to_load_from_cache
                repo, file, revision = HUB[name]
                if args.download and not try_to_load_from_cache(repo, file, revision=revision):
                    print(f"downloading {name}", flush=True)
                    path = load_hub(name)
                    if damaged(path, FILES[f"{name}/{path.name}"]):
                        path.resolve().unlink()  # the path is a link to it, or the file itself if the disk has no links
                        path.unlink(missing_ok=True)
                        raise ValueError(f"{path.name} arrived damaged (wrong checksum) and was deleted, run it again")
                hf_hub_download(repo, file, revision=revision, local_files_only=True)
                report(f"weights {name}")
                continue
            todo = [file for file in missing(folder) if file.startswith(f"{name}/")]
            if args.download and todo:
                download(name, folder, todo)
        except Exception as error:
            report(f"weights {name}", explain(name, error) if args.download else f"{type(error).__name__} (run with --download on the login node)")
            if args.download:
                break  # do not load the others for nothing
            continue
        for file, checksum in FILES.items():
            if file.startswith(f"{name}/"):
                path = folder / file
                report(f"weights {file}", "not there, run with --download" if not path.is_file()
                       else f"damaged (wrong checksum), delete {path} and run with --download" if damaged(path, checksum) else None)
    sys.exit(f"{len(problems)} problems" if problems else 0)


if __name__ == "__main__":
    main()
