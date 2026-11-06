import socket

import aiohttp

from ratatosk.app import start
from ratatosk.settings import Route, Settings, save_settings


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def can_connect(port) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


async def test_start_binds_all_ports_and_stop_shuts_everything_down(tmp_path):
    ports = [free_port() for _ in range(4)]
    settings = Settings(
        routes=[Route(ports[0], "llm", "plain"), Route(ports[1], "llm", "rp"), Route(ports[2], "image", backend="comfyui", address="http://127.0.0.1:1")],
        ui_port=ports[3], data_dir=str(tmp_path), model_folders=[{"path": str(tmp_path / "none"), "label": "x"}])
    save_settings(settings, tmp_path / "settings.json")
    service = await start(tmp_path / "settings.json")
    stopped = []
    real_stop = service.engine.stop

    async def spy():
        stopped.append(True)
        await real_stop()

    service.engine.stop = spy
    try:
        assert all(can_connect(p) for p in ports)
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{ports[0]}/v1/models") as resp:
                assert resp.status == 200
            async with session.get(f"http://127.0.0.1:{ports[3]}/api/status") as resp:
                assert resp.status == 200
    finally:
        await service.stop()
    assert stopped == [True]
    assert not any(can_connect(p) for p in ports)


async def test_saving_opens_and_closes_doors_without_a_restart(tmp_path):
    ports = [free_port() for _ in range(5)]
    base = Settings(routes=[Route(ports[0], "llm", "plain")], ui_port=ports[1], data_dir=str(tmp_path),
                    model_folders=[{"path": str(tmp_path / "none"), "label": "x"}], update_check=False)
    save_settings(base, tmp_path / "settings.json")
    service = await start(tmp_path / "settings.json")
    ui = f"http://127.0.0.1:{ports[1]}/api/settings"
    new = {"port": ports[2], "kind": "image", "backend": "sdwebui", "address": "http://127.0.0.1:1"}
    try:
        async with aiohttp.ClientSession() as session:
            routes = [{"port": ports[0], "kind": "llm", "profile": "plain"}]
            assert not can_connect(ports[2])
            async with session.put(ui, json={"routes": routes + [new]}) as resp:
                assert resp.status == 200
            assert can_connect(ports[2]) and can_connect(ports[0])  # the new door is open, the old one untouched
            async with session.put(ui, json={"routes": routes}) as resp:
                assert resp.status == 200
            assert not can_connect(ports[2]) and can_connect(ports[0])  # a removed door is closed
            with socket.socket() as taken:  # a port another program holds is refused and nothing changes
                taken.bind(("0.0.0.0", ports[3]))
                taken.listen()
                busy = {**new, "port": ports[3]}
                async with session.put(ui, json={"routes": routes + [busy]}) as resp:
                    assert resp.status == 400 and "could not be opened" in (await resp.json())["error"]
            async with session.get(ui) as resp:
                assert [r["port"] for r in (await resp.json())["routes"]] == [ports[0]]
    finally:
        await service.stop()
