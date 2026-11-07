"""Downloads the newest llama.cpp build into DEST/backend: the CUDA one if an NVIDIA GPU is found, else the CPU one.
Used by install.sh and install.ps1. Usage: python scripts/get_engine.py DEST

RATATOSK_CUDA=12 (or 13) forces a CUDA major version. The default is the newest CUDA 12 build for cards older than
Turing (CUDA 13 dropped them) and the newest build for the rest; if the driver is too old for it, force 12."""
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
WINDOWS = os.name == "nt"
OS, EXT = ("win", "zip") if WINDOWS else ("ubuntu", "tar.gz")


def pick(names: list[str], cuda_major: int | None) -> list[str]:
    """The archives to download from one release's file names: the program, plus the CUDA runtime for a CUDA build."""
    if cuda_major is None:
        cpu = "cpu-" if WINDOWS else ""
        return [n for n in names if re.fullmatch(rf"llama-b\d+-bin-{OS}-{cpu}x64\.{re.escape(EXT)}", n)][:1]
    found, wanted = {}, str(cuda_major) if cuda_major else r"\d+"
    for n in names:
        m = re.fullmatch(rf"llama-b\d+-bin-{OS}-cuda-({wanted})\.(\d+)-x64\.{re.escape(EXT)}", n)
        if m:
            found[(int(m.group(1)), int(m.group(2)))] = n
    if not found:
        return []
    major, minor = max(found)
    runtime = [n for n in names if re.fullmatch(rf"cudart-llama-(b\d+-)?bin-{OS}-cuda-{major}\.{minor}-x64\.{re.escape(EXT)}", n)]
    return [found[(major, minor)]] + runtime[:1] if runtime else []


def gpu_generation() -> float | None:
    """The oldest NVIDIA card's compute capability (6.1 for a GTX 1070), or None when there is no usable card."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15).stdout.split()
        return min(float(x) for x in out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def cuda_choice() -> int | None:
    """None: CPU build. 0: newest CUDA build. Otherwise the CUDA major version to use."""
    cap = gpu_generation()
    if cap is None:
        return None
    if os.environ.get("RATATOSK_CUDA"):
        return int(os.environ["RATATOSK_CUDA"])
    return 12 if cap < 7.5 else 0


def download(url: str, to: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "ratatosk-installer"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(to, "wb") as out:
        shutil.copyfileobj(resp, out)


def main(dest: Path) -> None:
    choice = cuda_choice()
    with urllib.request.urlopen(urllib.request.Request(API, headers={"User-Agent": "ratatosk-installer"}), timeout=60) as resp:
        releases = json.load(resp)
    for release in releases:  # the newest release that has the files we need
        assets = {a["name"]: a["browser_download_url"] for a in release["assets"]}
        wanted = pick(list(assets), choice)
        if wanted:
            break
    else:
        sys.exit("no llama.cpp release has a build for this machine; install llama-server yourself and set engine_dir")
    print(f"llama.cpp {release['tag_name']}: " + ("CUDA build" if choice is not None else "CPU build (no NVIDIA GPU found)"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in wanted:
            print(f"downloading {name}")
            download(assets[name], tmp / name)
            if name.endswith(".zip"):
                zipfile.ZipFile(tmp / name).extractall(tmp / "x")
            else:
                with tarfile.open(tmp / name) as t:
                    t.extractall(tmp / "x", **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        server = next((tmp / "x").rglob("llama-server.exe" if WINDOWS else "llama-server"), None)
        if server is None:
            sys.exit("the download has no llama-server in it")
        for lib in (tmp / "x").rglob("*.dll" if WINDOWS else "*.so*"):  # the CUDA runtime may unpack beside, not inside
            if not (server.parent / lib.name).exists():
                shutil.move(lib, server.parent / lib.name)
        backend = dest / "backend"
        shutil.rmtree(backend, ignore_errors=True)
        backend.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(server.parent, backend)
    print(subprocess.run([str(backend / server.name), "--version"], capture_output=True, text=True,
                         env={**os.environ, "LD_LIBRARY_PATH": str(backend)}).stderr.strip().splitlines()[-1:] or "installed")
    print(f"engine installed in {backend}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
