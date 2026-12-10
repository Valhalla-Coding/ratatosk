import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ratatosk import enginestore as es
from ratatosk.gpuqueue import GpuQueue

LINUX = ["llama-b9-bin-ubuntu-x64.tar.gz", "llama-b9-bin-ubuntu-vulkan-x64.tar.gz",
         "llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-b9-bin-ubuntu-cuda-13.5-x64.tar.gz",
         "cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b9-bin-ubuntu-cuda-13.5-x64.tar.gz"]
WIN = ["llama-b9-bin-win-cpu-x64.zip", "llama-b9-bin-win-cuda-12.4-x64.zip", "llama-b9-bin-win-cuda-13.5-x64.zip",
       "cudart-llama-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"]


def use(monkeypatch, windows):
    monkeypatch.setattr(es, "WINDOWS", windows)
    monkeypatch.setattr(es, "OS", "win" if windows else "ubuntu")
    monkeypatch.setattr(es, "EXT", "zip" if windows else "tar.gz")
    monkeypatch.setattr(es, "SERVER", "llama-server.exe" if windows else "llama-server")


def test_linux_picks_the_newest_cuda_build_allowed_with_its_runtime(monkeypatch):
    use(monkeypatch, False)
    assert es.pick(LINUX, 12) == ["llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz"]
    assert es.pick(LINUX, 13)[0].endswith("cuda-13.5-x64.tar.gz")
    assert es.pick(LINUX, 99)[0].endswith("cuda-13.5-x64.tar.gz")  # newest
    assert es.pick(LINUX, None) == ["llama-b9-bin-ubuntu-x64.tar.gz"]  # not the vulkan one


def test_windows_picks_the_same_way_and_a_missing_runtime_skips_the_release(monkeypatch):
    use(monkeypatch, True)
    assert es.pick(WIN, 12) == ["llama-b9-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assert es.pick(WIN, None) == ["llama-b9-bin-win-cpu-x64.zip"]
    assert es.pick(WIN[:3], 12) == [] and es.pick(WIN, 11) == []


def test_the_build_follows_the_card_and_the_driver(monkeypatch):
    monkeypatch.delenv("RATATOSK_CUDA", raising=False)
    assert es.cuda_major(None) is None
    assert es.cuda_major({"cap": 6.1, "cuda": 13}) == 12  # a GTX 1070: CUDA 13 dropped it
    assert es.cuda_major({"cap": 8.6, "cuda": 13}) == 13
    assert es.cuda_major({"cap": 8.6, "cuda": 12}) == 12  # the driver is too old for 13
    monkeypatch.setenv("RATATOSK_CUDA", "12")
    assert es.cuda_major({"cap": 8.6, "cuda": 13}) == 12


def test_a_driver_that_does_not_answer_is_never_taken_for_no_gpu(monkeypatch):
    monkeypatch.setattr(es.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def fails(*args):
        raise subprocess.CalledProcessError(18, "nvidia-smi")  # "Driver/library version mismatch"
    monkeypatch.setattr(es, "_smi", fails)
    with pytest.raises(es.DriverBroken):
        es.gpu()
    monkeypatch.setattr(es.shutil, "which", lambda name: None)
    assert es.gpu() is None


def release(tag, names):
    return {"tag_name": tag, "assets": [{"name": n, "browser_download_url": es.DOWNLOADS + tag + "/" + n} for n in names]}


def put_engine(folder: Path, tag):
    folder.mkdir(parents=True)
    (folder / es.SERVER).write_text("server")
    (folder / es.MARKER).write_text(json.dumps({"tag": tag, "build": "CUDA 12.8"}))


class FakeEngine:
    def __init__(self, fail=False):
        self.fail, self.started = fail, []

    async def stop(self):
        pass

    async def ensure(self, model, ctx, mmproj=None):
        self.started.append(model.name)
        if self.fail:
            raise RuntimeError("the engine exited with code 1 while starting")


async def updates(tmp_path, monkeypatch, engine, card={"name": "GTX 1070", "cap": 6.1, "driver": "580", "cuda": 13}):
    use(monkeypatch, False)
    monkeypatch.delenv("RATATOSK_CUDA", raising=False)
    queue = GpuQueue()
    queue.start()

    async def make_room():
        pass

    def fetcher(engine_dir, tag, assets, names, expect_gpu):
        assert expect_gpu and names[0].endswith("cuda-12.8-x64.tar.gz")
        put_engine(engine_dir / "backend.new", tag)

    settings = SimpleNamespace(engine_dir=str(tmp_path / "engine"), default_model="m", update_check=True, engine_auto_update=True)
    model = SimpleNamespace(id="m", path=tmp_path / "m.gguf", mmproj=None)
    u = es.EngineUpdates(settings, engine, SimpleNamespace(queue=queue, make_room=make_room), lambda: [model],
                         list_releases=lambda: [release("b13132", LINUX)], find_gpu=lambda: card, fetcher=fetcher)
    return u, queue


async def test_check_compares_versions_and_an_unknown_one_is_out_of_date(tmp_path, monkeypatch):
    u, queue = await updates(tmp_path, monkeypatch, FakeEngine())
    assert (await u.check())["state"] == "available"  # nothing installed
    put_engine(tmp_path / "engine" / "backend", "b13132")
    assert (await u.check())["state"] == "current"
    (tmp_path / "engine" / "backend" / es.MARKER).write_text(json.dumps({"tag": None, "build": ""}))  # LM Studio's copy
    result = await u.check()
    assert result["state"] == "available" and result["latest"] == {"tag": "b13132", "build": "CUDA 12.8", "url": result["latest"]["url"]}
    await queue.stop()


async def test_a_broken_driver_blocks_the_update(tmp_path, monkeypatch):
    def broken():
        raise es.DriverBroken("restart it")
    u, queue = await updates(tmp_path, monkeypatch, FakeEngine())
    u._gpu = broken
    assert (await u.check())["state"] == "broken"
    with pytest.raises(es.EngineUpdateError):
        await u.apply()
    await queue.stop()


async def test_apply_swaps_in_the_new_engine_after_it_loads_a_model(tmp_path, monkeypatch):
    engine = FakeEngine()
    u, queue = await updates(tmp_path, monkeypatch, engine)
    put_engine(tmp_path / "engine" / "backend", "b12000")
    (tmp_path / "engine" / "vendor").mkdir()  # LM Studio's CUDA libraries, from scripts/install_engine.sh
    await u.apply()
    assert es.installed(tmp_path / "engine")["tag"] == "b13132" and engine.started == ["m.gguf"]
    assert not (tmp_path / "engine" / "backend.old").exists() and u.result["state"] == "current" and u.progress is None
    assert not (tmp_path / "engine" / "vendor").exists()
    await queue.stop()


async def test_the_old_engine_comes_back_when_the_new_one_cannot_load(tmp_path, monkeypatch):
    u, queue = await updates(tmp_path, monkeypatch, FakeEngine(fail=True))
    put_engine(tmp_path / "engine" / "backend", "b12000")
    with pytest.raises(es.EngineUpdateError, match="old one is back"):
        await u.apply()
    assert es.installed(tmp_path / "engine")["tag"] == "b12000" and u.progress["error"]
    await queue.stop()


def test_downloads_only_come_from_llama_cpp_releases(tmp_path):
    with pytest.raises(es.EngineUpdateError, match="refusing"):
        es.fetch(tmp_path, "b1", {"x.tar.gz": "https://evil.example/x.tar.gz"}, ["x.tar.gz"], False)


def test_the_driver_cuda_version_is_read_from_old_and_new_headers():
    assert es.cuda_from_header("| NVIDIA-SMI 580.95   Driver Version: 580.95   CUDA Version: 13.0 |") == 13
    assert es.cuda_from_header("| NVIDIA-SMI 621.01   KMD Version: 621.01   CUDA UMD Version: 13.5 |") == 13
    assert es.cuda_from_header("no header") is None
