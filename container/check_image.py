"""Is a built image fine? Needs Docker and Python 3.11 or newer, nothing else. Exit code 1 if anything is wrong.

    python container/check_image.py <image> [word ...]

The name of the image has to end with -cpu or -cuda.
1. bash, ps and the main packages work, with and without --entrypoint "".
2. Python 3.11, exactly the packages of the lists in this folder, the versions of pipeline/requirements.txt, and the right CUDA version.
3. No file of pipeline/, no weights, no slide, no token and none of the words in the image, its layers (deleted files too) and its history.
   Without words: the path of this repository, and the home folder of whoever runs this. The home folder is not searched inside the files in
   site-packages: public packages hold paths of their own authors there, like /home/runner or /home/user. /root is not searched, the image has one.
   Words are searched everywhere, also as a part of a longer word.
"""

import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent / "pipeline"
CONTAINER = ["docker", "run", "--rm", "--label", "he-compartment-prediction", "--memory", "8g", "--network", "none", "--read-only", "--tmpfs", "/tmp",
             "-e", "HOME=/tmp", "--user", "12345:12345"]
VERSIONS = """import importlib.metadata as m, json, sys, torch
print(json.dumps([sys.version_info[:2], torch.version.cuda, [[d.metadata["Name"], d.version] for d in m.distributions()]]))"""
IMPORTS = "import torch, torchvision, timm, lazyslide_models, transformers, openslide, cv2, scipy, shapely, pandas, huggingface_hub, torch.export._trace"  # the last one is loaded with NuLite, and needs a user name
DATA = (".pth", ".pt", ".pt2", ".ckpt", ".safetensors", ".model", ".ndpi", ".svs", ".mrxs", ".geojson", ".tif", ".tiff")
TOKEN = re.compile(rb"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_(?:[A-Za-z0-9]{36,}|[0-9]+_eyJ[A-Za-z0-9_.-]{20,})|github_pat_[A-Za-z0-9_]{40,})")

PUBLIC = "site-packages/transformers/testing_utils"  # holds a public token of Hugging Face, for its own tests
PACKAGES = "usr/local/lib/python3.11/site-packages/"


def pins(path):
    lines = [line.strip() for line in path.read_text().splitlines()]
    return {name.lower().replace("_", "-"): version for name, version in (line.split("==") for line in lines if line and line[0] not in "#-")}


def commands(image):
    for entrypoint in ([], ["--entrypoint", ""]):
        run = subprocess.run([*CONTAINER, *entrypoint, image, "bash", "-c", 'ps && python -c "import torch, cv2, openslide; print(\'import\', \'worked\')"'], capture_output=True, text=True)
        how = '--entrypoint ""' if entrypoint else "without --entrypoint"
        print(f"bash, ps, import {how}: exit code {run.returncode}")
        if run.returncode:
            yield f"bash, ps, import {how}: {(run.stderr or run.stdout).strip()[-300:]}"
        elif "PID" not in run.stdout or "import worked" not in run.stdout:  # the exit code is also 0 if nothing ran
            yield f"bash, ps, import {how}: the command did not run. Does an entrypoint swallow it?"


def versions(image, variant):
    run = subprocess.run([*CONTAINER, image, "python", "-c", f"{IMPORTS}\n{VERSIONS}"], capture_output=True, text=True)
    if run.returncode:
        yield f"the packages do not import: {run.stderr.strip()[-300:]}"
        return
    result = run.stdout.strip().split("\n")[-1]
    if not result.startswith("[["):
        yield "versions: the command did not run. Does an entrypoint swallow it?"
        return
    python, cuda, packages = json.loads(result)
    there = {name.lower().replace("_", "-"): version for name, version in packages}
    print(f"Python {python[0]}.{python[1]}, {len(there)} packages, torch {there.get('torch')}, torch.version.cuda {cuda}")
    if python != [3, 11]:
        yield f"Python {python}, not 3.11"
    if cuda != {"cpu": None, "cuda": "12.6"}[variant]:
        yield f"torch.version.cuda is {cuda}"
    wanted = pins(HERE / "requirements.txt") | pins(HERE / f"torch-{'cpu' if variant == 'cpu' else 'cu126'}.txt")
    base = {"pip", "setuptools", "wheel"}  # from the base image
    for name in sorted((wanted.keys() | there.keys()) - base):
        if wanted.get(name) != there.get(name):
            yield f"{name}: {there.get(name)} instead of {wanted.get(name)} (lists in container/)"
    for name, version in pins(PIPELINE / "requirements.txt").items():
        if there.get(name, "").split("+")[0] != version:
            yield f"{name}: {there.get(name)} instead of {version} (pipeline/requirements.txt)"


def contents(image, words):
    ours = {hashlib.sha256(p.read_bytes()).digest(): p.name for p in PIPELINE.iterdir() if p.is_file()}
    home = None if words or Path.home() == Path("/root") else str(Path.home())
    words = words or [str(HERE.parent)]
    print(f"search for the {len(ours)} files of pipeline/, weights, slides, tokens and: {', '.join(words + [home] * bool(home))}")

    def text(where, content):
        if TOKEN.search(content) and PUBLIC not in where.replace("__pycache__/", ""):
            yield f"{where}: looks like a token"
        for word in words:
            if word.encode() in content:
                yield f"{where}: contains {word}"
        if home and not where.startswith(PACKAGES) and re.search(re.escape(home.encode()) + rb"(?![A-Za-z0-9_-])", content):
            yield f"{where}: contains {home}"

    history = subprocess.run(["docker", "history", "--no-trunc", image], capture_output=True, check=True).stdout
    yield from text("history", history)
    # docker save is read while it comes, so this script writes no copy of the image (Docker itself does for that time, in its own folder). manifest.json comes last: it says what is a layer and what the configuration.
    texts, layers, count = {}, set(), 0
    save = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE)
    with save, tarfile.open(fileobj=save.stdout, mode="r|") as saved:
        for part in saved:
            if not part.isfile():
                continue
            blob = saved.extractfile(part)
            if blob.peek(1)[:1] in (b"{", b"["):
                texts[part.name] = blob.read()
                continue
            layers.add(part.name)
            with tarfile.open(fileobj=blob, mode="r|*") as files:  # Docker saves layers with or without compression
                for file in files:
                    yield from text(f"name of {file.name}", f"/{file.name}".encode())
                    if not file.isfile():
                        continue
                    count += 1
                    content = files.extractfile(file).read()
                    yield from text(file.name, content)
                    if hashlib.sha256(content).digest() in ours:
                        yield f"{file.name}: is {ours[hashlib.sha256(content).digest()]} of pipeline/"
                    if file.name.endswith(DATA) and len(content) > 100_000:  # small ones: .pth files of Python, test images
                        yield f"{file.name}: weights or a slide?"
        save.stdout.read()  # the padding at the end, otherwise docker save ends with an error
    if save.returncode:
        sys.exit(f"docker save: exit code {save.returncode}")
    manifest = json.loads(texts["manifest.json"])[0]
    yield from text("configuration", texts[manifest["Config"]])
    if not_searched := set(manifest["Layers"]) - layers:
        sys.exit(f"layers that were not searched: {not_searched}")
    print(f"{len(manifest['Layers'])} layers, {count} files searched")


def main():
    if len(sys.argv) < 2 or not sys.argv[1].endswith(("-cpu", "-cuda")):
        sys.exit(__doc__)
    image, words = sys.argv[1], sys.argv[2:]
    wrong = [*commands(image), *versions(image, image.rsplit("-", 1)[1]), *contents(image, words)]
    print(*(f"WRONG: {w}" for w in wrong), sep="\n")
    print(f"{image}: {len(wrong)} problems" if wrong else f"{image}: fine")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
