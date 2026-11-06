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


async def test_no_repository_or_no_build_makes_no_request(github):
    assert (await check(github, update_repo=""))["state"] == "unknown"
    assert (await check(github, build="dev"))["state"] == "unknown"
    assert github["asked"] == []


async def test_github_being_down_is_an_error(github):
    github["url"] = "http://127.0.0.1:1"
    assert (await check(github))["state"] == "error"
