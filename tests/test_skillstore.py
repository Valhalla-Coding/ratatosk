import pytest
from aiohttp import web

from ratatosk.db import Db
from ratatosk.gateway_llm import AppContext
from ratatosk.gpuqueue import GpuQueue
from ratatosk.scheduler import Scheduler
from ratatosk.settings import Route, Settings, load_settings
from ratatosk.updates import Updates
from ratatosk.web import make_ui_app

COMMIT = "abc1234def5678"
HUMANIZER = "---\nname: humanizer\ndescription: |\n  Rewrite AI-sounding text.\n---\n# Humanizer\nKeep what it says.\n"


class FakeEngine:
    loaded = None
    pid = None

    async def count_tokens(self, text):
        return None


class FakeImages:
    async def pending(self):
        return 0


async def fake_gpu():
    return None


@pytest.fixture
async def rig(tmp_path, aiohttp_client, aiohttp_server):
    files = {"SKILL.md": HUMANIZER, "skills/tone/SKILL.md": "---\nname: tone\nposition: start\n---\nBe warm."}
    state = {"status": 200}

    async def commit(request):
        return web.json_response({"sha": COMMIT}, status=state["status"])

    async def tree(request):
        return web.json_response({"tree": [{"path": p, "type": "blob", "size": len(t)} for p, t in files.items()]
                                  + [{"path": "README.md", "type": "blob", "size": 5}, {"path": "skills", "type": "tree"}]})

    async def raw(request):
        text = files.get(request.match_info["path"])
        return web.Response(text=text) if text is not None else web.Response(status=404)

    fake = web.Application()
    fake.router.add_get("/repos/{owner}/{repo}/commits/HEAD", commit)
    fake.router.add_get("/repos/{owner}/{repo}/git/trees/{sha}", tree)
    fake.router.add_get("/{owner}/{repo}/{sha}/{path:.+}", raw)
    github = await aiohttp_server(fake)
    url = str(github.make_url("")).rstrip("/")
    settings = Settings(data_dir=str(tmp_path), github_api_url=url, github_raw_url=url,
                        routes=[Route(11434, "llm", skills=["humanizer", "tone"])])
    queue = GpuQueue()
    queue.start()
    engine = FakeEngine()
    ctx = AppContext(settings, Scheduler(settings, queue, engine, FakeImages()), engine, Db(tmp_path / "r.db"), lambda: [], {},
                     Updates(settings, None, "abc1234 2026-11-06"))

    class Rig:
        pass

    r = Rig()
    r.settings, r.state, r.tmp, r.path = settings, state, tmp_path, tmp_path / "settings.json"
    r.client = await aiohttp_client(make_ui_app(ctx, r.path, gpu_reader=fake_gpu))
    yield r
    await queue.stop()


async def find(rig, url="owner/repo"):
    return await rig.client.post("/api/skills/find", json={"url": url})


async def test_find_lists_every_skill_file_in_a_repository_and_names_it_after_its_folder(rig):
    data = await (await find(rig, "https://github.com/owner/repo")).json()
    assert data["repo"] == "owner/repo" and data["commit"] == COMMIT
    assert [(s["path"], s["name"], s["installed"]) for s in data["skills"]] == [("SKILL.md", "repo", False), ("skills/tone/SKILL.md", "tone", False)]


async def test_import_saves_each_skill_with_its_source_and_the_list_shows_what_it_costs(rig):
    resp = await rig.client.post("/api/skills/import", json={"repo": "owner/repo", "commit": COMMIT, "paths": ["SKILL.md", "skills/tone/SKILL.md"]})
    assert resp.status == 200 and (await resp.json())["added"] == ["repo", "tone"]
    assert (rig.tmp / "skills" / "tone" / "SKILL.md").read_text(encoding="utf-8").endswith("Be warm.")
    listing = {s["name"]: s for s in await (await rig.client.get("/api/skills")).json()}
    assert listing["repo"]["title"] == "humanizer" and listing["repo"]["description"] == "Rewrite AI-sounding text."
    assert listing["tone"]["position"] == "start" and listing["repo"]["tokens"] > 0 and listing["repo"]["exact"] is False  # the engine was not running
    assert listing["tone"]["source"]["repo"] == "owner/repo" and listing["tone"]["source"]["commit"] == COMMIT
    shown = await (await rig.client.get("/api/skills/tone")).json()
    assert shown["text"] == "Be warm."
    assert (await find(rig)).status == 200 and [s["installed"] for s in (await (await find(rig)).json())["skills"]] == [True, True]


@pytest.mark.parametrize("change", [{"paths": ["../evil/SKILL.md"]}, {"paths": ["README.md"]}, {"paths": []}, {"commit": "main"}, {"repo": "nope"}])
async def test_import_refuses_unsafe_or_malformed_requests(rig, change):
    body = {"repo": "owner/repo", "commit": COMMIT, "paths": ["SKILL.md"], **change}
    assert (await rig.client.post("/api/skills/import", json=body)).status == 400
    assert not (rig.tmp / "skills").exists()


async def test_find_reports_a_missing_repository_a_bad_address_and_rate_limiting(rig):
    assert (await find(rig, "not an address")).status == 400
    rig.state["status"] = 404
    assert (await find(rig)).status == 404
    rig.state["status"] = 403
    assert (await find(rig)).status == 429


async def test_removing_a_skill_deletes_its_folder_and_takes_it_off_every_door(rig):
    await rig.client.post("/api/skills/import", json={"repo": "owner/repo", "commit": COMMIT, "paths": ["skills/tone/SKILL.md"]})
    assert (await rig.client.delete("/api/skills/tone")).status == 200
    assert not (rig.tmp / "skills" / "tone").exists()
    assert rig.settings.routes[0].skills == ["humanizer"] and load_settings(rig.path).routes[0].skills == ["humanizer"]
    assert (await rig.client.delete("/api/skills/tone")).status == 404
    assert (await rig.client.delete("/api/skills/..")).status in (404, 405)
