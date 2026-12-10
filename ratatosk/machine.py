"""RAM, CPU and disk space for the Home tab's Machine card. psutil does the reading; without it the card leaves these out."""
import os

try:
    import psutil
    psutil.cpu_percent()  # the first reading is always 0; later ones cover the time since the previous call
except ImportError:  # an update that skipped new packages: nothing breaks, there is just less to see
    psutil = None


def read(engine_pid: int | None, gpu_processes: list[dict], folders: list[str]) -> dict | None:
    """RAM by program (Ratatosk, its engine and whatever holds the GPU), CPU use, and free space on each disk
    that holds one of `folders`."""
    if psutil is None:
        return None
    names = {os.getpid(): "Ratatosk"}
    if engine_pid:
        names[engine_pid] = "Ratatosk engine"
    for p in gpu_processes:
        names.setdefault(p["pid"], p["name"])
    held: dict[str, int] = {}
    for pid, name in names.items():
        try:
            held[name] = held.get(name, 0) + psutil.Process(pid).memory_info().rss
        except (psutil.Error, OSError):  # gone, or another user's program we may not look at
            continue
    mem = psutil.virtual_memory()
    return {"ram": {"total": mem.total, "used": mem.total - mem.available,
                    "processes": sorted(({"name": n, "bytes": b} for n, b in held.items()), key=lambda r: -r["bytes"])},
            "cpu": psutil.cpu_percent(), "disks": disks(folders)}


def disks(folders: list[str]) -> list[dict]:
    """One entry per disk, however many of the folders sit on it."""
    seen: dict[int, dict] = {}
    for folder in folders:
        try:
            device = os.stat(folder).st_dev
            if device in seen:
                seen[device]["folders"].append(folder)
                continue
            usage = psutil.disk_usage(folder)
        except OSError:  # a folder that is not there (yet), or a disk that is unplugged
            continue
        seen[device] = {"folders": [folder], "free": usage.free, "total": usage.total}
    return list(seen.values())
