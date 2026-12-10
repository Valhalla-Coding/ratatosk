import aiohttp
import pytest
from aiohttp import web

from ratatosk.settings import Settings
from ratatosk.updates import Updates


@pytest.fixture
async def github(aiohttp_server):
    """A fake GitHub: `answer` decides what the compare call returns."""
    state = {"status": 200, "body": {}, "asked": []}

    async def compare(request):
        state["asked"].append(request.match_info["spec"])
        return web.json_response(state["body"], status=state["status"])

    app = web.Application()
    app.router.add_get("/repos/{owner}/{name}/compare/{spec}", compare)

    async def tarball(request):
        return web.Response(body=state.get("tarball", b""), status=state.get("tarball_status", 200))

    app.router.add_get("/repos/{owner}/{name}/tarball/main", tarball)
    state["server"] = await aiohttp_server(app)
    state["url"] = str(state["server"].make_url("")).rstrip("/")
    return state


async def check(github, build="abc1234 2026-11-06", **settings):
    async with aiohttp.ClientSession() as session:
        return await Updates(Settings(**settings), session, build, api=github["url"]).check()


async def test_identical_means_up_to_date_and_asks_about_this_commit(github):
    github["body"] = {"status": "identical", "ahead_by": 0}
    result = await check(github)
    assert result["state"] == "current" and github["asked"] == ["abc1234...main"]


async def test_new_commits_are_counted_and_the_newest_is_described(github):
    github["body"] = {"status": "ahead", "ahead_by": 2, "commits": [
        {"sha": "1111111aaa", "commit": {"message": "Old", "committer": {"date": "2026-11-07T10:00:00Z"}}, "html_url": "u1"},
        {"sha": "2222222bbb", "commit": {"message": "Newest one\n\nbody", "committer": {"date": "2026-11-08T10:00:00Z"}}, "html_url": "u2"}]}
    result = await check(github)
    assert (result["state"], result["behind"]) == ("available", 2) and "2 new commits" in result["message"]
    assert result["latest"] == {"sha": "2222222", "date": "2026-11-08", "title": "Newest one", "url": "u2"}


async def test_a_build_github_does_not_know_is_unknown_not_an_error(github):
    github["status"] = 404
    assert (await check(github))["state"] == "unknown"


async def test_rate_limiting_is_reported_as_an_error(github):
    github["status"] = 403
    assert (await check(github))["state"] == "error"


async def test_a_local_build_that_is_ahead_of_github_is_not_an_update(github):
    github["body"] = {"status": "behind", "ahead_by": 0}
    assert (await check(github))["state"] == "newer"


async def test_no_build_id_makes_no_request(github):
    assert (await check(github, build="dev"))["state"] == "unknown"
    assert github["asked"] == []


async def test_github_being_down_is_an_error(github):
    github["url"] = "http://127.0.0.1:1"
    assert (await check(github))["state"] == "error"


def git(*args, cwd):
    import subprocess
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


async def test_apply_pulls_new_commits_into_a_checkout_and_reinstalls(tmp_path):
    import sys
    origin, mine = tmp_path / "origin", tmp_path / "mine"
    origin.mkdir()
    git("init", "-b", "main", cwd=origin)
    (origin / "pyproject.toml").write_text("x")
    git("add", ".", cwd=origin)
    git("commit", "-m", "one", cwd=origin)
    git("clone", str(origin), str(mine), cwd=tmp_path)
    (origin / "new.txt").write_text("new")
    git("add", ".", cwd=origin)
    git("commit", "-m", "two", cwd=origin)
    marker = tmp_path / "reinstalled"
    reinstall = lambda folder: [sys.executable, "-c", "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])", str(marker), folder]
    async with aiohttp.ClientSession() as session:
        updates = Updates(Settings(), session, "abc1234", root=mine, reinstall=reinstall)
        await updates.apply()
    assert (mine / "new.txt").exists() and marker.read_text() == str(mine)
    assert updates.progress == {"step": "Restarting", "n": 3, "of": 3, "error": None}


async def test_without_a_checkout_apply_downloads_the_newest_code_and_installs_from_it(github, tmp_path, monkeypatch):
    import io, sys, tarfile
    from ratatosk import updates as module
    monkeypatch.setattr(module, "checkout_root", lambda: None)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"[project]"
        info = tarfile.TarInfo("Valhalla-Coding-ratatosk-abc/pyproject.toml")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    github["tarball"] = buf.getvalue()
    marker = tmp_path / "installed-from"
    reinstall = lambda folder: [sys.executable, "-c", "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])", str(marker), folder]
    async with aiohttp.ClientSession() as session:
        updates = Updates(Settings(), session, "abc1234", api=github["url"], reinstall=reinstall)
        assert updates.root is None
        await updates.apply()
    assert marker.read_text().endswith("Valhalla-Coding-ratatosk-abc") and updates.progress["n"] == 3


async def test_a_failed_download_or_pull_is_reported_in_the_progress(github, tmp_path, monkeypatch):
    from ratatosk import updates as module
    from ratatosk.updates import UpdateError
    monkeypatch.setattr(module, "checkout_root", lambda: None)
    github["tarball_status"] = 500
    async with aiohttp.ClientSession() as session:
        updates = Updates(Settings(), session, "abc1234", api=github["url"])
        with pytest.raises(UpdateError, match="could not download"):
            await updates.apply()
        assert updates.progress["error"] and updates.progress["step"] == "Downloading"
        broken = Updates(Settings(), session, "abc1234", root=tmp_path)  # an empty folder: git has nothing to pull
        with pytest.raises(UpdateError, match="git pull failed"):
            await broken.apply()


def test_the_update_address_is_not_a_setting():
    # the settings page has no password, so anyone on the network could otherwise point "Update now" at their own code
    import inspect
    from ratatosk import updates
    assert "github_api_url" not in inspect.getsource(updates) and updates.API == "https://api.github.com"
