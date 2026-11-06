<p align="center"><img src="ratatosk/static/ratatosk-mark.svg" width="120" alt="Ratatosk, a squirrel with a messenger satchel"></p>

# Ratatosk

Traffic control for one GPU. Ratatosk sits in front of [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` (text and vision) and an image program such as [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (images) and lets several programs share a single graphics card without stepping on each other.

- **One queue, your order.** Requests wait in turn. A priority list says who goes first, by client address, program or door, and a "drop everything" line can cut in front of a running job.
- **Models swap themselves.** The right model is loaded when a request needs it, and the GPU is freed for the image program when a picture is next, and back again afterwards.
- **Speaks the common APIs.** OpenAI chat, completions and Responses, Anthropic Messages, and llama.cpp's own `/completion`, `/infill`, `/tokenize` and friends. Which API a request speaks is read from its path; no per-port setting.
- **Reads what a model can do.** Vision, tool use and reasoning are detected from the model itself and shown in the UI. Each door can switch any of them off.
- **Manages models.** Names a model answers to, delete, and add one by pasting a Hugging Face link.
- **A web page to see it work.** Live queue, GPU use and the programs holding it, a request log you can open up, and settings.

Status: early. Built and used on one machine (Ubuntu, GTX 1070 8 GB). Expect rough edges.

## What you need

- Linux with an NVIDIA GPU (the memory handling reads `nvidia-smi`)
- Python 3.11 or newer
- A CUDA build of `llama-server` from llama.cpp, in the layout described in `docs/idun-notes.md`
- An image program, if you want pictures. Run it on a different port than the door Ratatosk opens for it (default: ComfyUI on 8189, Ratatosk on 8188). See [Image programs](#image-programs)
- GGUF models in a folder Ratatosk can read

## Run it

```bash
python -m venv venv && venv/bin/pip install -e .
venv/bin/python -m ratatosk --config data/settings.json
```

Open `http://<this machine>:5960`. Settings are stored in `data/settings.json` and edited from the Settings tab. `deploy/ratatosk.service` runs it as a systemd user service.

Default doors: `11434` general text, `11435` roleplay (goes first, short replies), `8188` ComfyUI images. Point your apps at those. The UI shows each door's address with a copy button.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The tests use a fake `llama-server` and fake image programs, so no GPU is needed.

## More

- Design and decisions: `docs/superpowers/specs/`
- Build plans: `docs/superpowers/plans/`
- One real deployment, including measurements and how to roll back: `docs/idun-notes.md`, `docs/rollback.md`
- `scripts/capability_check.py` checks what a model can do through Ratatosk (text, chat, streaming, thinking, pictures, JSON schema, tools)

## License

MIT, see `LICENSE`.

## Image programs

An image door is a port plus the program behind it. Each door can have its own name, program and address, so ComfyUI and a Stable Diffusion WebUI can sit behind the same queue.

A program has to be able to **unload its model**. Ratatosk frees the GPU for text by telling the image program to drop what it holds, and cannot share the card with one that has no way to do that. Supported:

| Program | Pictures made by | Unload | Busy check |
|---|---|---|---|
| ComfyUI | `POST /prompt` | `POST /free` | `/queue` |
| Stable Diffusion WebUI (AUTOMATIC1111; Forge is untested) | `POST /sdapi/v1/txt2img`, `/img2img`, `/extra-single-image`, `/extra-batch-images` | `POST /sdapi/v1/unload-checkpoint` | `/sdapi/v1/progress` |
| Custom | the paths you list | the call you give, like `POST /unload` | none (the door is free once the picture call returns) |

Start Stable Diffusion WebUI with `--api`, or it has no `/sdapi` calls for Ratatosk to use. Each door in Settings has a Test connection button that checks the program answers the way its kind needs (nothing is unloaded by the test). A door's own port must differ from its program's.

Stable Diffusion WebUI's own page works through its door too: pressing Generate there is queued like any other picture, because Ratatosk recognises the page's generate request (its first argument is a `task(...)` id). Other clicks on the page pass straight through.

A custom door is refused unless it names an unload call. Everything else a program serves (its web page, model lists, uploads) passes straight through.

## Updates

Settings has an Updates section. Once a day (and whenever you press Check now) Ratatosk asks GitHub whether the `main` branch has commits your copy does not, using the commit id shown next to the name in the header. If so, the header says "update available" and Settings shows how many commits and the newest one. It never downloads or installs anything. Switch the daily check off, or point it at a fork, in the same section. The only thing sent is the request to `api.github.com`.

## Skills

A skill is a block of instructions that Ratatosk adds to every request on a text door, so a client does not need to carry it. Each text door has a Skills button in Settings: a list of the installed skills where a click switches one on or off, a running total of the tokens they add, and "Add skills from GitHub" (paste `owner/repo`; Ratatosk lists every `SKILL.md` in it, only when you ask).

- **Format.** A folder `skills/<name>/SKILL.md` in the data folder, in the layout Claude skills use: a header with `name`, `description`, optional `position` (`start` or `end`, default `end`) and optional `trigger` (comma-separated keywords; without it the skill is on for every request), then the text. Only that file is read. Nothing in a skill is ever run.
- **Placement.** `end` skills go last, where a model pays most attention: after the final user message, or just before the assistant's turn in a raw ChatML prompt. `start` skills go into the system text. A request that cannot take them is left alone, and the request's details say why.
- **Never stored.** The text is added on the way to the engine, so it is not in the client's chat history and cannot pile up. Each request's details list the skills it got and what they cost in tokens.
- **Cost.** Skills use the context. The window shows what the selected ones add, exactly while the engine is running and as an estimate otherwise, and warns above the `skills_budget` setting (600 tokens). A long skill such as [humanizer](https://github.com/blader/humanizer) is about 8,000 tokens, so this repository ships a short roleplay version, `skills/humanizer-rp` (about 300 tokens), that you can add the same way (see `skills/NOTICE.md` for its licence).
