import asyncio

import pytest

from ratatosk.gpuqueue import P_IMAGE, P_LLM, P_RP, P_TUNE, GpuQueue, Job


@pytest.fixture
async def q():
    queue = GpuQueue()
    queue.start()
    yield queue
    await queue.stop()


def recorder(order, label):
    async def run():
        order.append(label)
        return label

    return run


async def hold(q, gate, name="block", priority=P_LLM):
    """Submit a job that runs until `gate` is set; returns its submit task once it is running."""

    async def run():
        await gate.wait()

    task = asyncio.create_task(q.submit(Job(name, priority, run)))
    await asyncio.sleep(0.01)
    return task


async def test_priority_order(q):
    order, gate = [], asyncio.Event()
    blocker = await hold(q, gate)
    tasks = [asyncio.create_task(q.submit(Job(f"p{p}", p, recorder(order, p)))) for p in (P_IMAGE, P_RP, P_LLM)]
    await asyncio.sleep(0.01)
    gate.set()
    await asyncio.gather(blocker, *tasks)
    assert order == [P_RP, P_LLM, P_IMAGE]


async def test_one_at_a_time(q):
    active, peak = 0, 0

    async def run():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1

    await asyncio.gather(*(q.submit(Job(f"j{i}", P_LLM, run)) for i in range(5)))
    assert peak == 1


async def test_cancel_pending_never_runs(q):
    order, gate = [], asyncio.Event()
    blocker = await hold(q, gate)
    victim = asyncio.create_task(q.submit(Job("victim", P_LLM, recorder(order, "victim"))))
    await asyncio.sleep(0.01)
    assert q.snapshot()["pending"] == ["victim"]
    victim.cancel()
    await asyncio.sleep(0.01)
    assert q.snapshot()["pending"] == []
    gate.set()
    await blocker
    await q.submit(Job("after", P_LLM, recorder(order, "after")))
    assert order == ["after"]


async def test_cancel_running_frees_queue(q):
    state = {"cancelled": False}

    async def run():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    running = asyncio.create_task(q.submit(Job("long", P_LLM, run)))
    await asyncio.sleep(0.01)
    running.cancel()
    order = []
    await asyncio.wait_for(q.submit(Job("next", P_LLM, recorder(order, "next"))), 2)
    assert state["cancelled"] and order == ["next"]


async def test_after_runs_after_submit_returns_before_next_job(q):
    events = []

    async def run():
        events.append("run")
        return "result"

    async def after():
        await asyncio.sleep(0.05)
        events.append("after")

    assert await q.submit(Job("first", P_IMAGE, run, after)) == "result"
    assert events == ["run"]  # the caller already has its answer; the hold is still going
    await q.submit(Job("second", P_IMAGE, recorder(events, "second")))
    assert events == ["run", "after", "second"]


async def test_tune_job_preempted(q):
    state = {"cancelled": False}

    async def tune():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    tuning = asyncio.create_task(q.submit(Job("tune", P_TUNE, tune)))
    await asyncio.sleep(0.01)
    order = []
    await asyncio.wait_for(q.submit(Job("chat", P_RP, recorder(order, "chat"))), 2)
    with pytest.raises(asyncio.CancelledError):
        await tuning
    assert state["cancelled"] and order == ["chat"]


async def test_snapshot_shape(q):
    gate = asyncio.Event()
    blocker = await hold(q, gate, name="block")
    a = asyncio.create_task(q.submit(Job("late", P_IMAGE, recorder([], 1))))
    b = asyncio.create_task(q.submit(Job("early", P_RP, recorder([], 1))))
    await asyncio.sleep(0.01)
    snap = q.snapshot()
    assert snap["running"] == "block" and snap["pending"] == ["early", "late"]
    assert [(j["name"], j["state"]) for j in snap["jobs"]] == [("block", "running"), ("early", "waiting"), ("late", "waiting")]
    assert all(isinstance(j["seconds"], float) and j["seconds"] >= 0 for j in snap["jobs"])  # how long it has run or waited
    gate.set()
    await asyncio.gather(blocker, a, b)
    assert q.snapshot() == {"running": None, "pending": [], "jobs": []}


async def test_snapshot_names_the_client_and_door(q):
    gate = asyncio.Event()
    job = asyncio.create_task(q.submit(Job("llm:m", P_RP, gate.wait, door=11435, who="192.168.1.12 · node-fetch")))
    await asyncio.sleep(0.01)
    assert q.snapshot()["jobs"][0] | {"seconds": 0} == {"name": "llm:m", "state": "running", "door": 11435, "who": "192.168.1.12 · node-fetch", "seconds": 0, "id": 0, "tokens": 0}
    gate.set()
    await job


async def test_preempt_job_cancels_the_running_job_and_its_caller_learns_who(q):
    from ratatosk.gpuqueue import Preempted
    gate, order = asyncio.Event(), []
    victim = asyncio.create_task(q.submit(Job("victim", P_LLM, gate.wait)))
    await asyncio.sleep(0.01)
    result = await asyncio.wait_for(q.submit(Job("urgent", -1000, recorder(order, "urgent"), preempt=True, owner="me")), 2)
    assert result == "urgent"
    with pytest.raises(Preempted) as caught:
        await victim
    assert caught.value.by == "me"


async def test_preempt_job_waits_when_the_running_job_ranks_as_high(q):
    gate, order = asyncio.Event(), []
    first = asyncio.create_task(q.submit(Job("first", -1000, gate.wait, preempt=True, owner="a")))
    await asyncio.sleep(0.01)
    second = asyncio.create_task(q.submit(Job("second", -999, recorder(order, "second"), preempt=True, owner="b")))
    await asyncio.sleep(0.05)
    assert order == [] and not first.done()
    gate.set()
    await asyncio.wait_for(asyncio.gather(first, second), 2)
    assert order == ["second"]


async def test_preempting_a_job_that_is_holding_the_gpu_calls_its_cleanup(q):
    events, hold_open = [], asyncio.Event()

    async def run():
        return "queued"

    async def after():
        await hold_open.wait()

    async def on_preempt():
        events.append("interrupted")

    assert await q.submit(Job("image", P_IMAGE, run, after, on_preempt=on_preempt)) == "queued"
    await asyncio.wait_for(q.submit(Job("urgent", -1000, recorder(events, "urgent"), preempt=True, owner="me")), 2)
    assert events == ["interrupted", "urgent"]


async def test_cancel_drops_a_waiting_job_and_a_running_one_with_a_clean_error():
    import asyncio
    from ratatosk.gpuqueue import Preempted
    queue = GpuQueue()
    queue.start()
    gate = asyncio.Event()
    cleaned = []

    async def slow():
        await gate.wait()

    async def stopped():
        cleaned.append("interrupted")

    running = asyncio.create_task(queue.submit(Job("a", P_LLM, slow, on_preempt=stopped)))
    waiting = asyncio.create_task(queue.submit(Job("b", P_LLM, slow)))
    await asyncio.sleep(0.05)
    ids = {j["name"]: j["id"] for j in queue.snapshot()["jobs"]}
    assert queue.cancel(ids["b"]) and queue.cancel(ids["a"])
    for task in (running, waiting):
        with pytest.raises(Preempted, match="the dashboard"):
            await task
    await asyncio.sleep(0.05)
    assert cleaned == ["interrupted"]  # the running job's program was told to stop
    assert queue.snapshot()["jobs"] == [] and queue.cancel(ids["a"]) is False
    await queue.stop()
