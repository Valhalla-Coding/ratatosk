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

- Ubuntu or Windows, ideally with an NVIDIA GPU (the memory handling reads `nvidia-smi`; without one the engine runs on the CPU)
- Python 3.11 or newer
- `llama-server` from llama.cpp, which the installer downloads (below). To use your own, put it in `~/ratatosk/engine/backend` or set `engine_dir` in `settings.json` (the web page cannot change it, since it decides which program runs)
- An image program, if you want pictures. Run it on a different port than the door Ratatosk opens for it (default: ComfyUI on 8189, Ratatosk on 8188). See [Image programs](#image-programs)
- GGUF models in a folder Ratatosk can read

## Install and run

Download or clone this folder, then run the installer for your system:

```bash
./install.sh                                                # Ubuntu
```

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1        # Windows
```

It makes a virtualenv, installs Ratatosk, downloads the newest llama.cpp build into `~/ratatosk/engine` (the newest CUDA build the driver supports, CUDA 12 at most for cards older than Turing such as a GTX 10-series, and the CPU build without an NVIDIA GPU; `RATATOSK_CUDA=12` caps it). After that, Settings > Updates keeps llama.cpp up to date: once a day it looks for a newer build, swaps it in when no request needs the GPU, and puts the old one back if the new one cannot load the default model, and then asks two things:

- **Run in the background?** Yes: a systemd user service on Ubuntu, a hidden `pythonw` process on Windows. No: it runs in the terminal you are in and Ctrl+C stops it.
- **Start at boot?** Ubuntu: enables the service and lingering, so it starts before you log in. Windows: a scheduled task that starts at login (with a window unless you chose hidden). Run the installer again to change either answer.

On a desktop, Ratatosk puts an icon next to the clock: hover it to see what it is doing, right-click to open the web page or exit. It needs the `tray` extra, which the installers add; an older install gets it with `venv/bin/pip install pystray pillow` (Windows: `venv\Scripts\pip`) and a restart. Without a desktop (a systemd service) there is no icon.

Settings › Notifications chooses what the page tells you about: finished requests, requests waiting in line, model loads, benchmarks, updates, errors, background problems, and RAM or disks running full. They show as toasts on the page, and as desktop notifications when the tab is in the background and the browser allows it. Browsers allow desktop notifications only on https or localhost, so open `http://localhost:5960` on the Ratatosk machine to get them; a page opened by its network address gets the toasts only. The choices are kept per browser.

Windows allows the doors through its firewall the first time it asks. By hand instead:

```bash
python -m venv venv && venv/bin/pip install -e ".[tray]"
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

A ComfyUI door has one more option: **Let only the local network install nodes and models**. ComfyUI-Manager only installs from a browser when its `security_level` is `weak` (in `user/__manager/config.ini`), and `weak` lets anyone who can reach the page install code. With the option on, the door answers the manager's paths (`/manager`, `/customnode`, `/snapshot`, `/externalmodel`, also under `/api` and `/v2`) only to addresses on your own network (loopback, 10.x, 172.16-31.x, 192.168.x, link-local) and refuses the rest with 403. It looks at the address the connection came from, so it does not protect a door that sits behind a reverse proxy.

A custom door is refused unless it names an unload call. Everything else a program serves (its web page, model lists, uploads) passes straight through.

## Updates

Settings has an Updates section. Once a day (and whenever you press Check now) Ratatosk asks GitHub whether the `main` branch of this project has commits your copy does not, using the commit id shown next to the name in the header. If so, the header says "update available" and Settings shows how many commits and the newest one. The only thing sent is the request to `api.github.com`; switch the daily check off in the same section. The repository it looks at is fixed in the code, not a setting.

**Update now** replaces Check now once there is an update. A copy installed from a git checkout runs `git pull --ff-only` there (a local change makes it stop instead of overwriting); any other copy downloads the newest code from GitHub. Either way it reinstalls into its own virtualenv and restarts in place, with a progress bar (downloading, installing, restarting); the page reloads when Ratatosk is back, and a failure is shown with its reason. It refuses while a request or benchmark is running.

## Skills

A skill is a block of instructions that Ratatosk adds to every request on a text door, so a client does not need to carry it. Each text door has a Skills button in Settings: a list of the installed skills where a click switches one on or off, a running total of the tokens they add, and "Add skills from GitHub" (paste `owner/repo`; Ratatosk lists every `SKILL.md` in it, only when you ask).

- **Format.** A folder `skills/<name>/SKILL.md` in the data folder, in the layout Claude skills use: a header with `name`, `description`, optional `position` (`start` or `end`, default `end`) and optional `trigger` (comma-separated keywords; without it the skill is on for every request), then the text. Only that file is read. Nothing in a skill is ever run.
- **Placement.** `end` skills go last, where a model pays most attention: after the final user message, or just before the assistant's turn in a raw ChatML prompt. `start` skills go into the system text. A request that cannot take them is left alone, and the request's details say why.
- **Never stored.** The text is added on the way to the engine, so it is not in the client's chat history and cannot pile up. Each request's details list the skills it got and what they cost in tokens.
- **Cost.** Skills use the context. The window shows what the selected ones add, exactly while the engine is running and as an estimate otherwise, and warns above the `skills_budget` setting (600 tokens). A long skill such as [humanizer](https://github.com/blader/humanizer) is about 8,000 tokens, so this repository ships a short roleplay version, `skills/humanizer-rp` (about 300 tokens), that you can add the same way (see `skills/NOTICE.md` for its licence).

## Benchmarking

The Models list has a Benchmark button on every model. It loads the model at a context size you pick with a few different engine settings, measures real speed with a fixed prompt, and keeps what makes a typical chat request (a 4,000-token prompt and a 300-token reply) fastest. Both speeds count, since a long prompt and a short reply is what roleplay looks like.

- **What it varies.** The KV cache type (f16, q8_0, q4_0), the number of CPU threads (around this machine's core count) and flash attention. It is a coordinate descent: each step changes one setting on top of the best found so far. The number of GPU layers is left to the engine's own `--fit`.
- **Running it.** It runs at the lowest priority: any chat or image request pauses it, and it carries on by itself from the last measured setting after five minutes without any request (Stop ends it for good; Carry on starts it again by hand). "Benchmark every model not yet done" under the Models list runs the models that have no finished result at 16k tokens, smallest first. Each setting needs a model reload, so a big model on a slow disk takes a minute or two per setting.
- **Applying it.** Results are stored per model and context size. A setting is applied by itself only if it makes a typical request at least 5% faster, and then to every request for that model (from the closest context size that was tuned). The q4_0 cache is measured and shown but never applied by itself, because a speed test cannot see the quality it costs on long contexts; you can still pick it with its Use button. A per-model switch turns the tuned settings off, and Reset forgets the results.
