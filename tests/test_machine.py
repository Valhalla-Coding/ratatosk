import os

from ratatosk import machine


def test_one_entry_per_disk(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    found = machine.disks([str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "missing")])
    assert len(found) == 1 and found[0]["folders"] == [str(tmp_path / "a"), str(tmp_path / "b")]
    assert 0 < found[0]["free"] <= found[0]["total"]


def test_programs_are_named_and_gone_ones_skipped():
    got = machine.read(None, [{"pid": os.getpid(), "name": "python"}, {"pid": 2**22 + 12345, "name": "ComfyUI"}], [])
    assert [p["name"] for p in got["ram"]["processes"]] == ["Ratatosk"]  # Ratatosk's own name wins; a gone pid is left out
