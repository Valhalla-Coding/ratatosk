"""The icon next to the clock: hover for what Ratatosk is doing, right-click to open the web page or exit.
Needs the optional `tray` extra (pystray, Pillow) and a desktop; without either Ratatosk runs as before."""
import asyncio
import threading
import webbrowser
from pathlib import Path
from typing import Awaitable, Callable

TIP_MAX = 127  # Windows cuts tray tooltips at 127 characters


def status_text(snapshot: dict, loaded: tuple | None, progress: dict | None = None) -> str:
    """One line for the tooltip from the queue snapshot, the loaded (model path, ctx) and the engine's progress."""
    jobs = snapshot.get("jobs", [])
    running = next((j for j in jobs if j["state"] == "running"), None)
    waiting = sum(j["state"] == "waiting" for j in jobs)
    if running is None:
        text = f"idle, {Path(loaded[0]).stem} loaded" if loaded else "idle, no model loaded"
    else:
        name = running["name"]
        doing = ("writing with " + name[4:] if name.startswith("llm:") else "making a picture" if name == "image"
                 else "unloading the model" if name == "idle-stop" else "updating the engine" if name == "engine-update" else name)
        if name.startswith("llm:") and progress:
            if progress.get("written"):
                doing += f": {progress['written']:,} tokens written"
            elif progress.get("read") is not None:
                total = max(progress.get("prompt") or 0, running.get("tokens", 0))
                doing = f"reading the prompt for {name[4:]}: {progress['read']:,} of {total:,}"
        text = f"{doing} ({round(running['seconds'])} s)" + (f", {waiting} waiting" if waiting else "")
    text = "Ratatosk: " + text
    return text if len(text) <= TIP_MAX else text[:TIP_MAX - 1] + "…"


def start(loop: asyncio.AbstractEventLoop, on_exit: Callable[[], None], url: str, status: Callable[[], Awaitable[str]]):
    """Show the icon on its own thread and keep its text fresh from the event loop. Returns the icon, or None if
    there is no tray here (extra not installed, or no desktop, e.g. a systemd service on a server)."""
    try:
        import pystray
        from PIL import Image
        image = Image.open(Path(__file__).parent / "static" / "favicon.ico")  # 16, 32 and 48 px; the largest opens
        menu = pystray.Menu(
            pystray.MenuItem(lambda _: icon.title, None, enabled=False),  # Linux shows no tooltip, so the status is here too
            pystray.MenuItem("Open Ratatosk", lambda: webbrowser.open(url), default=True),
            pystray.MenuItem("Exit", lambda: loop.call_soon_threadsafe(on_exit)))  # a clean stop also stops the engine
        icon = pystray.Icon("ratatosk", image, "Ratatosk", menu)
    except Exception as exc:  # no display raises more than ImportError
        print(f"no tray icon: {exc}")
        return None
    threading.Thread(target=icon.run, daemon=True).start()

    async def refresh():
        while True:
            try:
                text = await status()
            except Exception:  # a hiccup reading the engine; try again at the next tick
                text = icon.title
            if text != icon.title:
                icon.title = text
                icon.update_menu()
            await asyncio.sleep(2)

    icon.refresh_task = loop.create_task(refresh())
    return icon


def stop(icon) -> None:
    if icon is not None:
        icon.refresh_task.cancel()
        icon.stop()  # before a restart too, or Windows keeps a dead icon until hovered
