"""Skills: blocks of instruction text that Ratatosk adds to a request on the doors that have them switched on.

A skill is a folder `<data folder>/skills/<name>/SKILL.md` (the layout Claude skills use). Only that text file is
read; scripts or other files beside it are ignored and nothing is ever run. The injected text is added to the
request on its way to the engine and never to the client's own chat history."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_BYTES = 200_000  # a skill is instructions, not a book
START, END = "start", "end"


@dataclass(frozen=True)
class Skill:
    name: str  # the folder name
    title: str
    description: str
    position: str  # START or END of the prompt
    trigger: tuple  # keywords; empty means always on when selected
    text: str
    source: dict = field(default_factory=dict, compare=False)  # where it was imported from, when it was


def estimate_tokens(text: str) -> int:
    """About how many tokens a text takes when the engine is not running to count them (the gateway's own rough rule)."""
    return max(1, len(text) // 3)


def _front_matter(raw: str) -> tuple[dict, str]:
    lines = raw.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    meta, i = {}, 1
    while i < len(lines) and lines[i].strip() != "---":
        match = re.match(r"^([A-Za-z_-]+):\s*(.*)$", lines[i])
        if match:  # nested or indented lines (a block scalar's body, "metadata:" children) are skipped or gathered below
            key, value = match[1].lower(), match[2].strip()
            if value in ("|", ">", "|-", ">-"):
                block = []
                while i + 1 < len(lines) and lines[i + 1].strip() != "---" and (not lines[i + 1].strip() or lines[i + 1][0] in " \t"):
                    i += 1
                    block.append(lines[i].strip())
                value = " ".join(x for x in block if x)
            meta[key] = value.strip("\"'")
        i += 1
    if i >= len(lines):  # never closed: it is all text
        return {}, raw
    return meta, "\n".join(lines[i + 1:]).strip()


def parse(raw: str, name: str, source: dict | None = None) -> Skill:
    meta, text = _front_matter(raw)
    trigger = tuple(k.strip().lower() for k in meta.get("trigger", "").split(",") if k.strip())
    position = START if meta.get("position", "").strip().lower() == START else END
    return Skill(name, meta.get("name") or name, meta.get("description", ""), position, trigger, text, source or {})


def skills_dir(data_dir: str) -> Path:
    return Path(data_dir) / "skills"


def _read(folder: Path) -> Skill | None:
    path = folder / "SKILL.md"
    try:
        if not path.is_file() or path.stat().st_size > MAX_BYTES:
            return None
        source = {}
        if (folder / "source.json").is_file():
            try:
                source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
            except ValueError:
                pass
        return parse(path.read_text(encoding="utf-8", errors="replace"), folder.name, source)
    except OSError:
        return None


def load_all(root: Path) -> list[Skill]:
    found = (_read(f) for f in sorted(root.iterdir()) if f.is_dir() and NAME.match(f.name)) if root.is_dir() else ()
    return [s for s in found if s]


def load_selected(root: Path, names: list[str]) -> list[Skill]:
    """The skills a door has switched on, in the door's order; a name with no folder any more is skipped."""
    found = (_read(root / n) for n in names if isinstance(n, str) and NAME.match(n))
    return [s for s in found if s]


def _triggered(skill: Skill, text: str) -> bool:
    low = text.lower()
    return not skill.trigger or any(k.lower() in low for k in skill.trigger)


def _append(content, block: str, kind: str = "text"):
    """A message's content with the block added at its end; the content may be text or a list of typed parts."""
    if isinstance(content, list):
        return [*content, {"type": kind, "text": block}]
    return f"{content}\n\n{block}" if isinstance(content, str) and content else block


def _prepend(content, block: str, kind: str = "text"):
    if isinstance(content, list):
        return [{"type": kind, "text": block}, *content]
    return f"{block}\n\n{content}" if isinstance(content, str) and content else block


def _last_user(items) -> dict | None:
    return next((m for m in reversed(items) if isinstance(m, dict) and m.get("role") == "user"), None)


def inject(body: dict, skills: list[Skill], path: str, prompt_text: str) -> dict | None:
    """Add the skills that apply to this request. Returns what was added ({"names", "text", "notes"}), or None when nothing was.

    `start` skills go at the very beginning (system text); `end` skills go last, where a model pays most attention:
    after the final user message, or just before the assistant's turn in a raw ChatML prompt. A request in a shape
    that cannot take them is left alone and the reason is returned in "notes"."""
    active = [s for s in skills if s.text and _triggered(s, prompt_text)]
    if not active:
        return None
    start = "\n\n".join(s.text for s in active if s.position == START)
    end = "\n\n".join(s.text for s in active if s.position == END)
    notes = []
    done = {START: False, END: False}
    messages, items = body.get("messages"), body.get("input")
    if isinstance(messages, list):
        if start:
            if path == "/v1/messages":  # Anthropic keeps the system text in its own field
                system = body.get("system")
                body["system"] = _prepend(system, start) if system else start
            elif messages and isinstance(messages[0], dict) and messages[0].get("role") in ("system", "developer"):
                messages[0]["content"] = _prepend(messages[0].get("content"), start)
            else:
                messages.insert(0, {"role": "system", "content": start})
            done[START] = True
        if end and (user := _last_user(messages)):
            user["content"] = _append(user.get("content"), end)
            done[END] = True
    elif isinstance(items, (list, str)):  # OpenAI Responses
        if start:
            body["instructions"] = _prepend(body.get("instructions"), start)
            done[START] = True
        if end and isinstance(items, str):
            body["input"], done[END] = _append(items, end), True
        elif end and (user := _last_user(items)):
            user["content"] = _append(user.get("content"), end, "input_text")
            done[END] = True
    elif isinstance(body.get("prompt"), str):  # a raw prompt: only the ChatML markers say where a turn begins
        prompt, marker = body["prompt"], "<|im_start|>assistant"
        if marker in prompt:
            if end:
                at = prompt.rindex(marker)
                prompt, done[END] = f"{prompt[:at]}<|im_start|>system\n{end}<|im_end|>\n{prompt[at:]}", True
            if start:
                prompt, done[START] = f"<|im_start|>system\n{start}<|im_end|>\n{prompt}", True
            body["prompt"] = prompt
        else:
            notes.append("the prompt has no chat markers, so no skill could be placed")
    for where, text in ((START, start), (END, end)):
        if text and not done[where] and not notes:
            notes.append(f"this kind of request has nowhere to put the skills that go at the {where}")
    names = [s.name for s in active if done[s.position]]
    if not names:
        return {"names": [], "text": "", "notes": notes}
    return {"names": names, "text": "\n\n".join(t for t, w in ((start, START), (end, END)) if t and done[w]), "notes": notes}
