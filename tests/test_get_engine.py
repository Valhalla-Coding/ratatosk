import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("get_engine", Path(__file__).parent.parent / "scripts" / "get_engine.py")
get_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(get_engine)

LINUX = ["llama-b9-bin-ubuntu-x64.tar.gz", "llama-b9-bin-ubuntu-vulkan-x64.tar.gz",
         "llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-b9-bin-ubuntu-cuda-13.5-x64.tar.gz",
         "cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b9-bin-ubuntu-cuda-13.5-x64.tar.gz"]
WIN = ["llama-b9-bin-win-cpu-x64.zip", "llama-b9-bin-win-cuda-12.4-x64.zip", "llama-b9-bin-win-cuda-13.5-x64.zip",
       "cudart-llama-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"]


def use(monkeypatch, windows):
    monkeypatch.setattr(get_engine, "WINDOWS", windows)
    monkeypatch.setattr(get_engine, "OS", "win" if windows else "ubuntu")
    monkeypatch.setattr(get_engine, "EXT", "zip" if windows else "tar.gz")


def test_linux_picks_the_cuda_build_with_its_runtime_and_the_plain_one_without_a_card(monkeypatch):
    use(monkeypatch, False)
    assert get_engine.pick(LINUX, 12) == ["llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz"]
    assert get_engine.pick(LINUX, 0)[0].endswith("cuda-13.5-x64.tar.gz")  # newest
    assert get_engine.pick(LINUX, None) == ["llama-b9-bin-ubuntu-x64.tar.gz"]  # not the vulkan one


def test_windows_picks_the_same_way_and_a_missing_runtime_skips_the_release(monkeypatch):
    use(monkeypatch, True)
    assert get_engine.pick(WIN, 12) == ["llama-b9-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assert get_engine.pick(WIN, None) == ["llama-b9-bin-win-cpu-x64.zip"]
    assert get_engine.pick(WIN[:3], 12) == [] and get_engine.pick(WIN, 14) == []
