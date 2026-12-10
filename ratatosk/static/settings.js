"use strict";
// The Settings tab. State lives in S (the working copy) and S0 (what is saved); the bar at the bottom counts the difference.
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.flat().filter(k => k !== null && k !== undefined && k !== false));
  return n;
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const clone = o => JSON.parse(JSON.stringify(o));
const PURPOSES = [["General text (apps, tools)", "llm", "plain"], ["Roleplay: goes first, short replies", "llm", "rp"], ["Images (a program that draws pictures)", "image", "plain"]];
// Each image program can free the GPU memory it holds; that is what lets text and pictures share one card.
const BACKENDS = { comfyui: ["ComfyUI", 8188, "http://127.0.0.1:8189"], sdwebui: ["Stable Diffusion WebUI", 7860, "http://127.0.0.1:7860"], custom: ["Custom", null, ""] };
const isDefaultAddress = a => !a || Object.values(BACKENDS).some(b => b[2] === a);
const purposeOf = r => r.kind === "image" ? 2 : r.profile === "rp" ? 1 : 0;
const doorTitle = r => r.name || (r.kind === "image" ? (BACKENDS[r.backend]?.[0] ?? "Image") + " images" : r.profile === "rp" ? "Roleplay" : "General text");
const SERVICE = new Set(["ui_port", "data_dir"]), ENGINE = new Set(["threads", "engine_dir", "engine_port"]);
const FEATURES = [["vision", "Vision"], ["reasoning", "Reasoning"], ["tools", "Tool use"]];

let S = null, S0 = "", MODELS = [], CLIENTS = [], found = null, downloads = [], pollTimer = null;
const openDoors = new Set();

const defaultPriority = routes => {
  const rank = r => r.kind === "llm" && r.profile === "rp" ? 0 : r.kind === "llm" ? 1 : 2;
  return [...routes].sort((a, b) => rank(a) - rank(b)).map(r => ({ door: r.port }));
};
const rules = () => S.priority ?? defaultPriority(S.routes);
const utc = ts => new Date(ts.replace(" ", "T") + "Z");
const ago = ts => {
  const s = Math.max(0, (Date.now() - utc(ts)) / 1000);
  return s < 90 ? "just now" : s < 5400 ? Math.round(s / 60) + " min ago" : s < 129600 ? Math.round(s / 3600) + " h ago" : Math.round(s / 86400) + " days ago";
};
const gb = n => n >= 2 ** 30 ? (n / 2 ** 30).toFixed(1) + " GB" : Math.round(n / 2 ** 20) + " MB";

function copyText(text, button) {
  const done = () => { const old = button.title; button.classList.add("done"); button.title = "Copied"; setTimeout(() => { button.classList.remove("done"); button.title = old; }, 1500); };
  if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text).then(done);
  const box = el("textarea", { value: text }); box.style.position = "fixed"; box.style.opacity = "0";  // plain http on a LAN has no clipboard API
  document.body.append(box); box.select(); try { document.execCommand("copy"); done(); } finally { box.remove(); }
}

const ICON = {
  chev: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M5 3l5 5-5 5"/></svg>',
  copy: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="5" y="5" width="8" height="8" rx="1.5"/><path d="M3 10.5V4a1.5 1.5 0 0 1 1.5-1.5H11"/></svg>',
  trash: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"/></svg>',
  vision: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2"/></svg>',
  tools: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M10.5 2.5a3 3 0 0 0-2.7 4L2.5 11.8a1.4 1.4 0 0 0 2 2L9.8 8.5a3 3 0 0 0 4-2.7L12 7.5 9.5 5z"/></svg>',
  reasoning: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M8 2v12"/></svg>',
};
const withIcon = (svg, tag, props) => { const n = el(tag, props); n.insertAdjacentHTML("afterbegin", svg); return n; };

// ---------- dirty tracking and the save bar
function changes() {
  const o = JSON.parse(S0), out = { n: 0, service: false, engine: false };
  for (const k of Object.keys(S)) {
    if (k === "routes") {
      for (let i = 0; i < Math.max(S.routes.length, o.routes.length); i++) {
        const a = S.routes[i], b = o.routes[i];
        if (same(a, b)) continue;
        out.n++;
      }
    } else if (!same(S[k], o[k])) {
      out.n++;
      if (SERVICE.has(k)) out.service = true;
      if (ENGINE.has(k)) out.engine = true;
    }
  }
  return out;
}

function updateBar() {
  const c = changes(), bar = document.getElementById("savebar");
  bar.hidden = c.n === 0;
  document.getElementById("save-count").textContent = c.n;
  document.getElementById("save-note").textContent = (c.n === 1 ? " unsaved change" : " unsaved changes") +
    (c.service ? " (restarts the service)" : c.engine ? " (restarts the engine)" : "");
}

// ---------- doors
function doorRow(r, i) {
  const image = r.kind === "image", open = openDoors.has(i);
  const label = el("b"), port = el("span", { className: "dim" });
  const live = JSON.parse(S0).routes.some(x => x.port === r.port && x.kind === r.kind);  // saved, so the service is listening on it
  const url = el("b", { className: "p" });
  const refresh = () => {
    label.textContent = doorTitle(r); port.textContent = "port " + r.port; url.textContent = r.port;
  };
  const chev = withIcon(ICON.chev, "button", { type: "button", className: "chev", ariaLabel: "Show settings for this door", onclick: () => { open ? openDoors.delete(i) : openDoors.add(i); drawDoors(); } });
  chev.setAttribute("aria-expanded", String(open));
  const copy = withIcon(ICON.copy, "button", { type: "button", className: "copy", title: "Copy address", ariaLabel: "Copy address" });
  copy.onclick = () => copyText(`http://${location.hostname}:${r.port}`, copy);
  const main = el("tr", { className: "door" + (open ? " open" : "") },
    el("td", {}, chev), el("td", {}, label, " ", port), el("td", { className: live ? "st-ok" : "st-new", textContent: live ? "listening" : "not saved yet", title: live ? "" : "Press Save at the bottom to open this door" }),
    el("td", {}, el("span", { className: "addr" }, el("code", {}, `http://${location.hostname}:`, url), copy)),
    el("td", { className: "act", id: "act-" + r.port }));
  refresh();
  if (!open) return [main];

  const portIn = el("input", { type: "number", value: r.port, ariaLabel: "Port" });
  let listed = r.port;  // the port the priority lines were last written with
  portIn.oninput = () => { r.port = +portIn.value; refresh(); updateBar(); };
  portIn.onchange = () => {  // only when the edit is finished, and never onto another door's port, so lines cannot merge
    if (S.routes.some((x, n) => n !== i && x.port === r.port)) return;
    if (S.priority) for (const line of S.priority) if (line.door === listed) line.door = r.port;
    listed = r.port; drawPriority(); updateBar();
  };
  const purpose = el("select", { ariaLabel: "What it is for" }, PURPOSES.map((p, n) => new Option(p[0], n, false, n === purposeOf(r))));
  purpose.onchange = () => {
    const [, kind, profile] = PURPOSES[+purpose.value];
    r.kind = kind; r.profile = profile;
    if (kind === "image") { r.backend = r.backend || "comfyui"; r.address = r.address || "http://127.0.0.1:8189"; }
    if (kind === "llm") { r.max_tokens = profile === "rp" ? 1024 : 0; r.allow = r.allow || { vision: true, reasoning: true, tools: true }; }
    drawDoors(); drawPriority(); updateBar();
  };
  const words = el("small", { className: "dim" });
  const limit = r.max_tokens ?? (r.profile === "rp" ? S.max_tokens_cap : S.max_tokens_cap_plain);
  const reply = el("input", { type: "number", min: 0, value: limit || "", placeholder: "no limit", ariaLabel: "Longest reply in tokens, empty for no limit" });
  const showWords = () => words.textContent = +reply.value ? "≈ " + Math.round(reply.value * 0.75).toLocaleString() + " words"
    : "runs until done or the context is full; empty is best for models that think";
  reply.oninput = () => { r.max_tokens = Math.max(0, Math.round(+reply.value) || 0); showWords(); updateBar(); };
  showWords();
  const allow = r.allow || { vision: true, reasoning: true, tools: true };
  const feats = el("fieldset", { className: "textonly" }, el("legend", { textContent: "Allowed on this door" }),
    FEATURES.map(([key, name]) => {
      const box = el("input", { type: "checkbox", checked: allow[key] !== false });
      box.onchange = () => { r.allow = { ...(r.allow || allow), [key]: box.checked }; updateBar(); };
      return el("label", {}, box, " " + name);
    }));
  const skillsBtn = el("button", { type: "button", className: "small", textContent: "Skills (" + (r.skills || []).length + " on)" });
  skillsBtn.onclick = () => openSkills(r);
  const remove = el("button", { type: "button", className: "small danger-text", textContent: "Remove door" });
  remove.onclick = () => {
    S.routes.splice(i, 1);
    if (S.priority) S.priority = S.priority.filter(l => l.door !== r.port);
    openDoors.clear(); drawDoors(); drawPriority(); updateBar();
  };
  const nameIn = el("input", { type: "text", value: r.name || "", placeholder: doorTitle({ ...r, name: "" }), ariaLabel: "Name" });
  nameIn.oninput = () => { r.name = nameIn.value.trim(); refresh(); drawPriority(); updateBar(); };
  const field = (key, label, props = {}) => {
    const input = el("input", { type: "text", value: r[key] ?? "", ...props });
    input.oninput = () => { r[key] = input.value.trim(); updateBar(); };
    return el("label", {}, el("span", { textContent: label }), input);
  };
  const program = el("select", { ariaLabel: "Program" }, Object.entries(BACKENDS).map(([key, b]) => new Option(b[0], key, false, key === r.backend)));
  program.onchange = () => { r.backend = program.value; if (isDefaultAddress(r.address)) r.address = BACKENDS[r.backend][2]; if (r.backend !== "custom") { r.job_paths = []; r.unload = ""; } refresh(); drawDoors(); updateBar(); };
  const usual = BACKENDS[r.backend]?.[1];
  const imageFields = !image ? [] : [
    el("label", {}, el("span", { textContent: "Program" }), program),
    field("address", "Its address", { placeholder: "http://127.0.0.1:8189" }),
    r.backend === "custom" ? field("unload", "Call that frees its memory", { placeholder: "POST /unload" }) : null,
    r.backend === "custom" ? el("label", {}, el("span", { textContent: "Calls that make a picture" }),
      Object.assign(el("input", { type: "text", value: (r.job_paths || []).join(", "), placeholder: "/generate, /edit" }), { oninput(e) { r.job_paths = e.target.value.split(",").map(x => x.trim()).filter(Boolean); updateBar(); } })) : null,
    r.backend === "comfyui" ? el("label", { className: "plain" }, Object.assign(el("input", { type: "checkbox", checked: !!r.lan_only }), { onchange(e) { r.lan_only = e.target.checked; updateBar(); } }),
      " Let only the local network install nodes and models (ComfyUI-Manager). Use this if you set its security level to weak.") : null,
    el("p", { className: "note dim", textContent: (usual ? "Apps made for " + BACKENDS[r.backend][0] + " look for it on port " + usual + ", so that is the port to give this door if they should find it. " : "") + "The program itself has to run on another port, the address above." + (r.backend === "sdwebui" ? " Start it with --api, or Ratatosk cannot unload it." : "") }),
    testRow(r)];
  const panel = el("div", { className: "panel" },
    el("label", {}, el("span", { textContent: "Name" }), nameIn),
    el("label", {}, el("span", { textContent: "Port" }), portIn),
    el("label", {}, el("span", { textContent: "What it is for" }), purpose),
    ...imageFields,
    image ? null : el("label", {}, el("span", { textContent: "Longest reply" }), el("span", { className: "inl" }, reply, " tokens ", words)),
    image ? null : feats,
    image ? null : el("label", {}, el("span", { textContent: "Skills" }), skillsBtn),
    remove);
  return [main, el("tr", { className: "detail" }, el("td"), el("td", { colSpan: 4 }, panel))];
}

function testRow(r) {
  const out = el("span", { className: "dim" }), btn = el("button", { type: "button", className: "small", textContent: "Test connection" });
  btn.onclick = async () => {
    out.className = "dim"; out.textContent = "Testing…";
    const res = await fetch("/api/doors/test", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(r) });
    const d = res.ok ? await res.json() : { ok: false, message: "The test failed." };
    out.className = d.ok ? "good" : "err"; out.textContent = d.message;
  };
  return el("p", {}, btn, " ", out);
}

// ---------- skills: instruction blocks added to every request on a text door
let skillList = [], skillDoor = null;
const tok = s => (s.exact ? "" : "about ") + s.tokens.toLocaleString("sv-SE") + " tokens";

async function openSkills(r) {
  skillDoor = r; r.skills = r.skills || [];
  document.getElementById("skills-door").textContent = doorTitle(r) + " (port " + r.port + ")";
  skillList = await (await fetch("/api/skills")).json();
  document.getElementById("skills-found").replaceChildren();
  drawSkills();
  document.getElementById("skillsdlg").showModal();
}

function drawSkills() {
  const r = skillDoor, body = document.getElementById("skills-body"), on = new Set(r.skills);
  const setSkills = () => {
    r.skills = [...r.skills.filter(n => !skillList.some(s => s.name === n)), ...skillList.filter(s => on.has(s.name)).map(s => s.name)];
    drawSkills(); updateBar();
  };
  body.replaceChildren(...(skillList.length ? skillList.map(sk => {
    const box = el("input", { type: "checkbox", checked: on.has(sk.name), ariaLabel: sk.title });
    box.onchange = () => { box.checked ? on.add(sk.name) : on.delete(sk.name); setSkills(); };
    const rm = el("button", { type: "button", className: "rm", textContent: "×", title: "Remove this skill from the disk", ariaLabel: "Remove " + sk.title });
    rm.onclick = async e => {
      e.preventDefault();
      if (!confirm("Remove the skill " + sk.title + " from the disk? Every door that uses it loses it.")) return;
      await fetch("/api/skills/" + sk.name, { method: "DELETE" });
      skillList = skillList.filter(x => x.name !== sk.name);
      for (const route of S.routes) route.skills = (route.skills || []).filter(n => n !== sk.name);
      S0 = JSON.stringify({ ...JSON.parse(S0), routes: JSON.parse(S0).routes.map(x => ({ ...x, skills: (x.skills || []).filter(n => n !== sk.name) })) });  // already saved on disk
      on.delete(sk.name); drawSkills(); updateBar();
    };
    return el("label", { className: "pick row" }, box,
      el("span", { className: "what" }, el("b", { textContent: sk.title }), " ", el("span", { className: "dim", textContent: (sk.description || "").slice(0, 110) })),
      el("span", { className: "pill wait", title: sk.trigger.length ? "Only when the request mentions: " + sk.trigger.join(", ") : "Added to every request", textContent: sk.position === "start" ? "at the start" : "at the end" }),
      el("span", { className: "dim", textContent: tok(sk) }), rm);
  }) : [el("p", { className: "dim", textContent: "No skills installed yet. Add some from GitHub below." })]));
  const chosen = skillList.filter(s => on.has(s.name)), total = chosen.reduce((n, s) => n + s.tokens, 0), over = total > S.skills_budget;
  const totalBox = document.getElementById("skills-total");
  totalBox.className = over ? "err" : "dim";
  totalBox.textContent = chosen.length ? `${chosen.length} on · adds ${chosen.some(s => !s.exact) ? "about " : ""}${total.toLocaleString("sv-SE")} tokens to every request`
    + (over ? `, over the budget of ${S.skills_budget.toLocaleString("sv-SE")}: that much of the context goes to skills instead of the conversation` : "") : "None on.";
}

async function findSkills() {
  const out = document.getElementById("skills-found"), url = document.getElementById("skills-url").value.trim();
  out.replaceChildren(el("span", { className: "dim", textContent: "Looking…" }));
  const res = await fetch("/api/skills/find", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }) });
  const data = await res.json();
  if (!res.ok) { out.replaceChildren(el("span", { className: "err", textContent: data.error })); return; }
  if (!data.skills.length) { out.replaceChildren(el("span", { className: "dim", textContent: "No SKILL.md files in " + data.repo })); return; }
  const chosen = new Set(), go = el("button", { type: "button", className: "act", textContent: "Add selected", disabled: true });
  const rows = data.skills.map(f => {
    const box = el("input", { type: "checkbox", ariaLabel: f.name });
    box.onchange = () => { box.checked ? chosen.add(f.path) : chosen.delete(f.path); go.disabled = !chosen.size; };
    return el("label", { className: "pick row" }, box, el("span", { className: "what", textContent: f.name + (f.path.includes("/") ? "  (" + f.path + ")" : "") }),
      el("span", { className: "dim", textContent: "about " + f.tokens.toLocaleString("sv-SE") + " tokens" }), f.installed ? el("span", { className: "pill wait", textContent: "installed, will be replaced" }) : null);
  });
  go.onclick = async () => {
    const res2 = await fetch("/api/skills/import", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ repo: data.repo, commit: data.commit, paths: [...chosen] }) });
    if (!res2.ok) { out.replaceChildren(el("span", { className: "err", textContent: (await res2.json()).error })); return; }
    skillList = await (await fetch("/api/skills")).json();
    out.replaceChildren(el("span", { className: "good", textContent: "Added. Switch them on in the list above." })); drawSkills();
  };
  out.replaceChildren(el("div", { className: "dim", textContent: data.repo + " · skills are read as text only; nothing in them is run" }), ...rows, go);
}

function drawDoors() {
  const body = document.getElementById("doors-body"); body.replaceChildren();
  S.routes.forEach((r, i) => body.append(...doorRow(r, i)));
  if (window.lastDoors) drawActivity(window.lastDoors);
}

function drawActivity(doors) {
  window.lastDoors = doors;
  for (const [port, d] of Object.entries(doors)) {
    const cell = document.getElementById("act-" + port); if (!cell) continue;
    const text = d.busy ? "working now" : d.last_seen ? `${d.today} today · last ${ago(d.last_seen)}` : "no requests yet";
    cell.replaceChildren(el("i", { className: "dot" + (d.busy ? " busy" : ""), title: d.busy ? "working now" : "idle" }), text);
  }
}

function addDoor() {
  const used = S.routes.map(r => r.port); let port = 11436; while (used.includes(port)) port++;
  S.routes.push({ port, kind: "llm", profile: "plain", max_tokens: null, allow: { vision: true, reasoning: true, tools: true } });
  if (S.priority) S.priority.push({ door: port });
  openDoors.add(S.routes.length - 1); drawDoors(); drawPriority(); updateBar();
}

// ---------- priority list
const lineName = line => line.label || (line.door !== undefined
  ? (() => { const r = S.routes.find(x => x.port === line.door); return (r ? doorTitle(r) : "Door") + " door"; })()
  : (line.agent ? line.agent.split(/[\s\/]/)[0] + " · " : "") + line.client);
const lineDetail = line => line.door !== undefined ? "port " + line.door : (line.agent ? line.client + " · " + line.agent.slice(0, 40) : "any program");
let dragFrom = null;

function setRules(list) { S.priority = list; drawPriority(); updateBar(); }

function drawPriority() {
  const list = document.getElementById("plist"); list.replaceChildren();
  const all = rules();
  all.forEach((line, i) => {
    const grip = el("button", { type: "button", className: "grip", textContent: "⠿", ariaLabel: "Move line (Alt+Up or Alt+Down)", title: "Drag to move" });
    const drop = el("input", { type: "checkbox", checked: !!line.drop });
    drop.onchange = () => {
      const next = clone(all); next[i].drop = drop.checked;
      setRules([...next.filter(l => l.drop), ...next.filter(l => !l.drop)]);  // drop-everything lines always sit on top
    };
    const rm = el("button", { type: "button", className: "rm", textContent: "×", ariaLabel: "Remove line", onclick: () => setRules(clone(all).filter((_, n) => n !== i)) });
    const li = el("li", { className: "pr" + (line.drop ? " danger" : ""), draggable: false },
      grip, el("span", { className: "what" }, el("b", { textContent: lineName(line) }), " ", el("span", { className: "dim", textContent: lineDetail(line) })),
      el("label", { className: "dng" }, drop, " Drop everything"), rm);
    grip.onmousedown = () => { li.draggable = true; };
    li.ondragstart = e => { dragFrom = i; li.classList.add("drag"); e.dataTransfer.effectAllowed = "move"; };
    li.ondragend = () => { li.draggable = false; li.classList.remove("drag"); dragFrom = null; };
    li.ondragover = e => { if (dragFrom !== null) e.preventDefault(); };
    li.ondrop = e => {
      e.preventDefault(); if (dragFrom === null || dragFrom === i) return;
      const next = clone(all), [moved] = next.splice(dragFrom, 1); next.splice(i, 0, moved);
      setRules([...next.filter(l => l.drop), ...next.filter(l => !l.drop)]);
    };
    grip.onkeydown = e => {
      if (!e.altKey || !["ArrowUp", "ArrowDown"].includes(e.key)) return;
      const to = i + (e.key === "ArrowUp" ? -1 : 1); if (to < 0 || to >= all.length) return;
      e.preventDefault(); const next = clone(all), [moved] = next.splice(i, 1); next.splice(to, 0, moved);
      setRules([...next.filter(l => l.drop), ...next.filter(l => !l.drop)]);
      list.children[Math.min(to, list.children.length - 1)]?.querySelector(".grip")?.focus();
    };
    list.append(li);
  });
  list.append(el("li", { className: "else" }, el("span", { className: "what" }, el("b", { textContent: "Everything else" }), " ", el("span", { className: "dim", textContent: "waits in turn, first come first served" }))));
}

async function suggestions() {
  const q = document.getElementById("padd").value.trim().toLowerCase(), have = rules();
  const out = [];
  try { CLIENTS = await (await fetch("/api/clients")).json(); } catch (e) { /* the list is only a convenience */ }
  for (const c of CLIENTS) {
    if (have.some(l => l.client === c.client && (l.agent || "") === c.agent.split(/[\s\/]/)[0])) continue;
    const program = c.agent.split(/[\s\/]/)[0];  // the program name, not the whole version-stamped string, so a line outlives updates
    const line = { client: c.client, ...(program ? { agent: program } : {}) };
    const text = `${lineName(line)} · ${c.client}`;
    if ((text + c.agent).toLowerCase().includes(q)) out.push([text, `${c.count} request${c.count === 1 ? "" : "s"} · ${ago(c.last_seen)}`, line]);
  }
  for (const r of S.routes) {
    if (have.some(l => l.door === r.port)) continue;
    const line = { door: r.port }, text = lineName(line) + " · port " + r.port;
    if (text.toLowerCase().includes(q)) out.push([text, "a door", line]);
  }
  return out;
}

async function showSuggestions() {
  const box = document.getElementById("psug"), items = await suggestions();
  box.replaceChildren(...items.map(([text, note, line]) => el("li", { onmousedown: e => { e.preventDefault(); setRules([...rules(), line]); document.getElementById("padd").value = ""; box.hidden = true; } },
    el("span", { textContent: text }), el("small", { textContent: note }))));
  box.hidden = !items.length;
}

// ---------- models
const modelNames = m => Object.entries(S.aliases).filter(([, v]) => [m.id, m.path.toLowerCase()].includes(v.toLowerCase())).map(([n]) => n);
const allNames = () => new Set(Object.keys(S.aliases));

function suggestNames(m) {
  const family = m.id.replace(/([-_.](q\d[\w]*|f16|bf16|fp16|f32|iq\d[\w]*))+$/i, "");
  const parts = m.path.split(/[\\/]/), publisher = parts.length > 3 ? parts[parts.length - 3].toLowerCase() : "";
  const family2 = family.replace(/-gguf$/i, "");
  return [...new Set([family2, m.id, publisher && publisher + "/" + family2])].filter(n => n && !allNames().has(n));
}

function capPill(kind, name) {
  const p = withIcon(ICON[kind], "span", { className: "cap " + kind });
  p.append(name);
  return p;
}

// The best reply speed any benchmark measured for this model, with the setting and context it came from.
function speedCell(m) {
  let best = null;
  for (const d of tuneData.results) for (const c of d.model === m.id ? d.candidates : []) {
    if (!c.error && Number(c.gen_ps) > (best ? best.c.gen_ps : 0)) best = { c, bucket: d.bucket };
  }
  if (best) return el("td", { className: "nowrap n", title: `${best.c.name}, ${best.bucket / 1024}k context`, textContent: Number(best.c.gen_ps).toFixed(1) + " tok/s" });
  const failed = tuneData.results.filter(d => d.model === m.id && d.state === "error").pop();
  return failed ? el("td", { className: "n" }, el("span", { className: "pill err", title: failed.message, textContent: "won't start" }),
      el("div", { className: "dim small", style: "max-width:14rem;text-align:right", textContent: failed.message.replace(/^.*(while starting|default settings):\s*/, "") }))
    : el("td", { className: "nowrap n dim", title: "Not benchmarked yet", textContent: "N/A" });
}

// Will it run on the GPU? The same estimate the download list uses.
function fitPill(fit) {
  if (!fit) return null;
  const [text, kind, why] = fit.state === "gpu" ? ["fits the GPU", "ok", "The whole model fits in the GPU's memory: full speed."]
    : fit.state === "ram" ? ["part in RAM", "warn", "About " + gb(fit.ram_bytes) + " sits in normal memory. Slower than a model that fits the GPU; " +
      "how much slower depends on the model: mixture-of-experts models (A3B and the like) lose far less than dense ones. The benchmark shows the real speed."]
    : ["bigger than RAM", "warn", "Bigger than the GPU and RAM together, so the engine reads parts from disk as it goes. Dense models get very slow; " +
      "mixture-of-experts models (A3B and the like) can still be usable. The benchmark shows the real speed."];
  return el("span", { className: "pill " + kind, title: why, textContent: text });
}

function drawModels() {
  const body = document.getElementById("models-body"); body.replaceChildren();
  if (!MODELS.length) body.append(el("tr", {}, el("td", { colSpan: 6, className: "dim", textContent: "No models found in the model folders yet. Add one below, or put .gguf files in a model folder." })));
  for (const m of MODELS) {
    const pills = FEATURES.filter(([k]) => m.capabilities[k]).map(([k, name]) => capPill(k, name));
    const chips = modelNames(m).map(n => el("span", { className: "chip" }, n, el("button", { type: "button", className: "x", textContent: "×", ariaLabel: "Remove name " + n, onclick: () => { delete S.aliases[n]; drawModels(); updateBar(); } })));
    const add = el("button", { type: "button", className: "chip add", textContent: "+ name", onclick: () => nameDialog(m) });
    const radio = el("input", { type: "radio", name: "default-model", checked: S.default_model.toLowerCase() === m.id, ariaLabel: "Default model " + m.file });
    radio.onchange = () => { S.default_model = m.id; updateBar(); };
    const trash = withIcon(ICON.trash, "button", { type: "button", className: "trash", title: "Delete from disk", ariaLabel: "Delete " + m.file, onclick: () => deleteDialog(m) });
    const bench = el("button", { type: "button", className: "small", textContent: "Benchmark", title: "Find the settings that make this model fastest", onclick: () => openTune(m) });
    body.append(el("tr", { className: "model" }, el("td", {}, radio),
      el("td", {}, el("b", { textContent: m.file.replace(/\.gguf$/i, "") }), el("div", { className: "caps" }, pills.length ? pills : el("span", { className: "dim", textContent: "text only" }))),
      el("td", { className: "nowrap" }, gb(m.size), el("div", {}, fitPill(m.fit))), speedCell(m), el("td", {}, chips, add), el("td", { className: "nowrap" }, bench, " ", trash)));
  }
}

// ---------- benchmark: which engine settings make this model fastest
let tuneModel = null, tuneTimer = null, tuneData = { running: null, buckets: [], results: [] };

async function loadTune() { tuneData = await (await fetch("/api/tune")).json(); drawModels(); drawTune(); }

async function openTune(m) {
  tuneModel = m;
  document.getElementById("tune-model").textContent = m.file.replace(/\.gguf$/i, "");
  await loadTune();
  const sel = document.getElementById("tune-bucket");
  if (!sel.options.length) sel.replaceChildren(...tuneData.buckets.map(b => new Option((b / 1024) + "k tokens", b, false, b === 16384)));
  drawTune();
  document.getElementById("tunedlg").showModal();
}

const describeRun = run => run.current === "waiting" ? "Waiting for the GPU to be free."
  : run.current === "waiting for a quiet moment" ? "Paused: a request came in. It carries on after a few minutes without requests." : "Measuring: " + run.current + ".";

function drawTuneAll() {
  const run = tuneData.running, stop = document.getElementById("tune-all-stop"), go = document.getElementById("tune-all");
  go.disabled = !!run; stop.hidden = !run;
  const name = run && MODELS.find(x => x.id === run.model);
  document.getElementById("tune-all-status").textContent = run
    ? `Benchmarking ${run.position} of ${run.of}${name ? ": " + name.file.replace(/\.gguf$/i, "") : ""}. ${describeRun(run)}` : "";
}

function drawTune() {
  drawTuneAll();
  const m = tuneModel; if (!m) { clearTimeout(tuneTimer); if (tuneData.running) tuneTimer = setTimeout(loadTune, 2000); return; }
  const bucket = +document.getElementById("tune-bucket").value || 16384, run = tuneData.running;
  const mine = run && run.model === m.id, busy = !!run;
  const doc = tuneData.results.find(d => d.model === m.id && d.bucket === bucket);
  const go = document.getElementById("tune-go"), stop = document.getElementById("tune-stop"), status = document.getElementById("tune-status");
  go.disabled = busy; go.textContent = doc && doc.state === "paused" ? "Carry on" : doc && doc.state === "done" ? "Run again" : "Start";
  stop.hidden = !mine;
  status.className = doc && doc.state === "error" ? "err" : "dim";
  status.textContent = mine ? `${describeRun(run)} (${run.done} of about ${run.total} done)`
    : busy ? "Another model is being benchmarked." : doc ? doc.message : "Not benchmarked at this context size yet.";
  const table = document.getElementById("tune-table"), rows = document.getElementById("tune-rows");
  table.hidden = !doc || !doc.candidates.length; rows.replaceChildren();
  for (const c of (doc ? doc.candidates : [])) {
    const inUse = (doc.applied_name || "default") === c.name || (c.name === "default" && !(doc.applied || []).length);
    const use = el("button", { type: "button", className: "small", textContent: inUse ? "in use" : "Use", disabled: inUse || !!c.error });
    use.onclick = async () => { await fetch("/api/tune/apply", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: m.id, bucket, name: c.name }) }); loadTune(); };
    const label = c.name + (c.informational ? " (quality cost not measured)" : "");
    rows.append(el("tr", { className: inUse ? "best" : "" },
      el("td", { textContent: label }),
      c.error ? el("td", { className: "err", colSpan: 3, textContent: c.error }) : el("td", { className: "n", textContent: c.gen_ps }),
      ...(c.error ? [] : [el("td", { className: "n", textContent: c.prompt_ps }), el("td", { className: "n", textContent: c.typical_s + " s" })]),
      el("td", {}, use)));
  }
  document.getElementById("tune-use").checked = !S.tuned_off.includes(m.id);
  clearTimeout(tuneTimer);
  if (busy) tuneTimer = setTimeout(loadTune, 2000);
}

function initTune() {
  document.getElementById("tune-bucket").onchange = drawTune;
  document.getElementById("tune-go").onclick = async () => {
    const res = await fetch("/api/tune/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: tuneModel.id, bucket: +document.getElementById("tune-bucket").value }) });
    if (!res.ok) document.getElementById("tune-status").textContent = (await res.json()).error;
    loadTune();
  };
  document.getElementById("tune-stop").onclick = async () => { await fetch("/api/tune/stop", { method: "POST" }); loadTune(); };
  document.getElementById("tune-reset").onclick = async () => {
    if (!confirm("Forget the benchmark results for this model? Its tuned settings stop being used.")) return;
    await fetch("/api/tune/" + encodeURIComponent(tuneModel.id), { method: "DELETE" }); loadTune();
  };
  document.getElementById("tune-use").onchange = e => {
    const off = new Set(S.tuned_off); e.target.checked ? off.delete(tuneModel.id) : off.add(tuneModel.id);
    S.tuned_off = [...off]; updateBar();
  };
  const dlg = document.getElementById("tunedlg");
  document.getElementById("tune-close").onclick = () => dlg.close();
  dlg.addEventListener("close", () => { clearTimeout(tuneTimer); loadTune(); });
  document.getElementById("tune-all").onclick = async () => {
    const res = await fetch("/api/tune/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ all: true, bucket: 16384 }) });
    if (!res.ok) document.getElementById("tune-all-status").textContent = (await res.json()).error;
    else loadTune();
  };
  document.getElementById("tune-all-stop").onclick = async () => { await fetch("/api/tune/stop", { method: "POST" }); loadTune(); };
}

function nameDialog(m) {
  const dlg = document.getElementById("namedlg"), box = document.getElementById("presets"), custom = document.getElementById("custom"), err = document.getElementById("dlgerr");
  document.getElementById("dlgmodel").textContent = m.file; custom.value = ""; err.textContent = "";
  const add = name => {
    name = name.trim();
    if (!name) { err.textContent = "Type a name first."; return false; }
    if (allNames().has(name) || MODELS.some(x => x.id === name.toLowerCase() && x !== m)) { err.textContent = "That name is already in use."; return false; }
    S.aliases[name] = m.id; drawModels(); updateBar(); dlg.close(); return true;
  };
  const names = suggestNames(m);
  box.replaceChildren(...(names.length ? names.map(n => el("button", { type: "button", className: "chip pre", textContent: n, onclick: () => add(n) })) : [el("span", { className: "dim", textContent: "Every suggestion is already in use." })]));
  document.getElementById("addname").onclick = e => { e.preventDefault(); add(custom.value); };
  dlg.showModal(); custom.focus();
}

function deleteDialog(m) {
  const dlg = document.getElementById("deldlg"), err = document.getElementById("delerr"); err.textContent = "";
  document.getElementById("delmodel").textContent = m.file;
  document.getElementById("delok").onclick = async e => {
    e.preventDefault();
    const res = await fetch("/api/models/" + encodeURIComponent(m.id), { method: "DELETE" });
    if (!res.ok) { err.textContent = (await res.json()).error; return; }
    for (const [n, v] of Object.entries(S.aliases)) if ([m.id, m.path.toLowerCase()].includes(v.toLowerCase())) delete S.aliases[n];
    if (S.default_model.toLowerCase() === m.id) S.default_model = "";
    const base = JSON.parse(S0);  // the server already saved this; keep the baseline in step so it is not counted as unsaved
    for (const [n, v] of Object.entries(base.aliases)) if ([m.id, m.path.toLowerCase()].includes(v.toLowerCase())) delete base.aliases[n];
    if (base.default_model.toLowerCase() === m.id) base.default_model = "";
    S0 = JSON.stringify(base); dlg.close(); await loadModels(); updateBar();
  };
  dlg.showModal();
}

async function loadModels() { MODELS = await (await fetch("/api/models")).json(); drawModels(); if (document.getElementById("tune-all")) loadTune(); }

async function findFiles() {
  const out = document.getElementById("find-out"), url = document.getElementById("hf-url").value.trim();
  out.replaceChildren(el("span", { className: "dim", textContent: "Looking…" }));
  const res = await fetch("/api/models/find", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }) });
  const data = await res.json();
  if (!res.ok) { out.replaceChildren(el("span", { className: "err", textContent: data.error })); return; }
  found = data;
  if (!data.files.length) { out.replaceChildren(el("span", { className: "dim", textContent: "No .gguf files in " + data.repo })); return; }
  const vision = data.vision[0], withVision = el("input", { type: "checkbox", checked: true });
  const chosen = new Set(data.files.filter(f => f.recommended).map(f => f.file));  // a click on a row toggles it
  const go = el("button", { type: "button", className: "act" });
  const refreshGo = () => {
    const picked = data.files.filter(f => chosen.has(f.file)), total = picked.reduce((n, f) => n + f.size, 0);
    go.textContent = picked.length ? `Download selected (${picked.length}, ${gb(total)})` : "Download selected";
    go.disabled = !picked.length;
  };
  const verdict = f => f.fit.state === "gpu" ? ["fits on the GPU", "ok"] : f.fit.state === "ram" ? ["about " + gb(f.fit.ram_bytes) + " in RAM", "warn"] : ["bigger than RAM: reads from disk", "warn"];
  const rows = data.files.map(f => {
    const box = el("input", { type: "checkbox", checked: chosen.has(f.file), ariaLabel: f.name });
    box.onchange = () => { box.checked ? chosen.add(f.file) : chosen.delete(f.file); refreshGo(); };
    const [text, kind] = verdict(f);
    return el("label", { className: "pick row" }, box,
      el("span", { className: "what" }, f.name, f.parts > 1 ? el("span", { className: "dim", textContent: ` (${f.parts} parts)` }) : null),
      el("span", { className: "dim", textContent: gb(f.size) }), el("span", { className: "pill " + kind, textContent: text }),
      f.recommended ? el("span", { className: "pill rec", textContent: "recommended" }) : null);
  });
  const hw = data.hardware, mem = hw.vram ? `${gb(hw.vram)} of GPU memory` : "no GPU found", ram = hw.ram ? `, ${gb(hw.ram)} of RAM free` : "";
  go.onclick = async () => {
    const picks = data.files.filter(f => chosen.has(f.file)).map(f => f.files);
    const res2 = await fetch("/api/models/download", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ repo: data.repo, picks, ...(vision && withVision.checked ? { vision: vision.file } : {}) }) });
    if (!res2.ok) { document.getElementById("dl-box").replaceChildren(el("span", { className: "err", textContent: (await res2.json()).error })); return; }
    out.replaceChildren(); pollDownloads();
  };
  refreshGo();
  out.replaceChildren(el("div", { className: "dim", textContent: data.repo + " · this machine has " + mem + ram + ". The labels are estimates; the engine makes the real split." }), ...rows,
    vision ? el("label", { className: "pick" }, withVision, ` Also download its vision file (${vision.file}, ${gb(vision.size)})`) : null, go);
}

async function pollDownloads() {
  clearTimeout(pollTimer);
  downloads = await (await fetch("/api/models/downloads")).json();
  document.getElementById("dl-box").replaceChildren(...downloads.slice(-6).map(d => el("div", { className: "dl" },
    `${d.repo}/${d.file}: `, d.status === "queued" ? "waiting for its turn" : d.status === "running" ? Math.round(100 * d.done / Math.max(1, d.total)) + "% of " + gb(d.total)
      : d.status === "done" ? "done" : el("span", { className: "err", textContent: "failed (" + d.error + "), choose it again to resume" }))));
  if (downloads.some(d => d.status === "running")) pollTimer = setTimeout(pollDownloads, 1000);
  else if (downloads.length) loadModels();
}

// ---------- the rest
function numField(label, key, unit, hint) {
  const input = el("input", { type: "number", value: S[key], ariaLabel: label });
  input.oninput = () => { S[key] = +input.value; updateBar(); };
  return el("div", { className: "frow" }, el("div", { className: "what" }, el("b", { textContent: label }), hint ? el("span", { className: "dim", textContent: hint }) : null), el("span", {}, input, unit ? " " + unit : ""));
}
function textField(label, key, hint) {
  const input = el("input", { type: "text", value: S[key], ariaLabel: label });
  input.oninput = () => { S[key] = input.value; updateBar(); };
  return el("div", { className: "frow" }, el("div", { className: "what" }, el("b", { textContent: label }), hint ? el("span", { className: "dim", textContent: hint }) : null), input);
}

function fixedField(label, key, hint) {
  return el("div", { className: "frow" }, el("div", { className: "what" }, el("b", { textContent: label }), el("span", { className: "dim", textContent: hint })),
    el("code", { textContent: S[key] }));
}

function checkField(label, key, hint) {
  const box = el("input", { type: "checkbox", checked: !!S[key], ariaLabel: label });
  box.onchange = () => { S[key] = box.checked; updateBar(); };
  return el("div", { className: "frow" }, el("div", { className: "what" }, el("b", { textContent: label }), hint ? el("span", { className: "dim", textContent: hint }) : null), box);
}

let upd = {}, updPoll = null, updWasRunning = false;

// Follows a running update through the restart; the new process has no update running, which is the sign to reload.
function pollUpdate() {
  clearTimeout(updPoll);
  updPoll = setTimeout(async () => {
    try {
      upd = await (await fetch("/api/update")).json();
      if (!upd.progress && updWasRunning) return location.reload();
      updWasRunning = !!upd.progress;
    } catch (e) { /* the service is restarting */ }
    drawUpdates();
    if (updWasRunning && !(upd.progress && upd.progress.error)) pollUpdate();
  }, 1000);
}

function updateButton() {
  const btn = el("button", { type: "button", className: "act", textContent: "Update now" });
  btn.onclick = async () => {
    if (!confirm("Update now? Ratatosk downloads the new version and restarts, which takes a few seconds.")) return;
    btn.disabled = true;
    const res = await fetch("/api/update/apply", { method: "POST" });
    if (!res.ok) { btn.disabled = false; alert((await res.json()).error); return; }
    updWasRunning = true; upd.progress = { step: "Downloading", n: 1, of: 3, error: null };
    drawUpdates(); pollUpdate();
  };
  return btn;
}

function drawUpdates() {
  const box = document.getElementById("upd-box"), run = upd.progress;
  if (run && !run.error && !updWasRunning) { updWasRunning = true; pollUpdate(); }  // the page was opened mid-update
  if (run && !run.error) {
    box.replaceChildren(
      el("p", {}, run.n === run.of ? "Restarting… Ratatosk is back in a few seconds and this page reloads." : `${run.step}… (step ${run.n} of ${run.of})`),
      Object.assign(el("progress", { max: run.of, value: run.n }), { style: "width:100%" }));
    return;
  }
  const check = el("button", { type: "button", className: "small", textContent: "Check now" });
  check.onclick = async () => {
    check.disabled = true; check.textContent = "Checking…";
    const res = await fetch("/api/update/check", { method: "POST" }); upd = res.ok ? await res.json() : { state: "error", message: "The check failed." };
    drawUpdates();
  };
  const l = upd.latest;
  box.replaceChildren(
    el("p", { className: upd.state === "available" ? "good" : upd.state === "error" ? "err" : "" }, upd.message || "Not checked yet since the service started."),
    ...(l ? [el("p", { className: "dim" }, "Newest: ", el("a", { href: l.url, target: "_blank", rel: "noopener", textContent: l.sha }), " " + l.date + " · " + l.title)] : []),
    el("p", { className: "dim" }, "This copy: build " + (upd.build || document.getElementById("build").textContent.replace(/^build /, "")) + (upd.checked ? " · checked " + ago(upd.checked) : "")),
    ...(run && run.error ? [el("p", { className: "err", textContent: "The update failed while " + run.step.toLowerCase() + ": " + run.error })] : []),
    upd.state === "available" ? updateButton() : check);  // a check is pointless once an update is known
}

let eng = {}, engPoll = null;

async function pollEngine() {
  clearTimeout(engPoll);
  try { eng = await (await fetch("/api/engine-update")).json(); } catch (e) { /* the service is restarting */ }
  drawEngineUpdates();
  if (eng.progress && !eng.progress.error) engPoll = setTimeout(pollEngine, 1500);
}

function drawEngineUpdates() {
  const box = document.getElementById("eng-box"), run = eng.progress, have = eng.installed, l = eng.latest, g = eng.gpu;
  if (!box) return;
  const btn = (text, cls, url, ask) => {
    const b = el("button", { type: "button", className: cls, textContent: text });
    b.onclick = async () => {
      if (ask && !confirm(ask)) return;
      b.disabled = true; b.textContent = url.endsWith("check") ? "Checking…" : "Starting…";
      const res = await fetch(url, { method: "POST" });
      if (!res.ok) { alert((await res.json()).error || "That failed."); }
      pollEngine();
    };
    return b;
  };
  const facts = [
    "Installed: " + (!have ? "none" : (have.tag || "unknown version") + (have.build ? " (" + have.build + ")" : "")),
    l ? "Newest that fits: " + l.tag + " (" + l.build + ")" : "",
    g ? "GPU: " + g.name + " · driver " + g.driver + " · CUDA up to " + g.cuda : eng.state && eng.state !== "broken" ? "No NVIDIA GPU: the CPU build is used." : "",
  ].filter(Boolean);
  if (run && !run.error) {
    box.replaceChildren(el("p", {}, run.step + "…" + (run.step === "Waiting for the GPU" ? " It is installed as soon as no request needs the GPU." : "")),
      el("p", { className: "dim", textContent: facts.join(" · ") }));
    return;
  }
  box.replaceChildren(
    el("p", { className: eng.state === "available" ? "good" : eng.state === "error" || eng.state === "broken" ? "err" : "" }, eng.message || "Not checked yet since the service started."),
    el("p", { className: "dim", textContent: facts.join(" · ") + (eng.checked ? " · checked " + ago(eng.checked) : "") }),
    ...(run && run.error ? [el("p", { className: "err", textContent: "The engine update failed while " + run.step.toLowerCase() + ": " + run.error })] : []),
    eng.state === "available"
      ? btn("Update engine now", "act", "/api/engine-update/apply", "Download the newest llama.cpp now? It is swapped in when no request needs the GPU, and tested by loading the default model; if that fails, the old engine is put back.")
      : btn("Check now", "small", "/api/engine-update/check"));
}

function drawFields() {
  document.getElementById("upd-fields").replaceChildren(
    checkField("Look for updates once a day", "update_check", "Asks GitHub only; nothing about your setup is sent."),
    checkField("Keep the engine up to date by itself", "engine_auto_update", "Installs a newer llama.cpp when the daily check finds one. The old engine comes back if the new one cannot load a model."));
  drawUpdates(); drawEngineUpdates();
  document.getElementById("gpu-fields").replaceChildren(
    numField("Unload the model when idle for", "idle_minutes", "minutes", "Frees the GPU for images."),
    numField("Tell an image app \"GPU busy\" after waiting", "image_wait_seconds", "seconds"));
  document.getElementById("gpu-adv").replaceChildren(
    numField("CPU threads", "threads", "", "Fewer is often faster when the GPU does the work."),
    numField("Room kept free for a reply", "reply_reserve", "tokens"),
    numField("…when the model thinks first", "thinking_reserve", "tokens", "Picked before the request runs, so a long think fits without a reload. More room is slower on a small GPU."),
    numField("Most one picture may cost", "image_max_tokens", "tokens"));
  document.getElementById("hist-fields").replaceChildren(numField("Keep prompts and replies for the newest", "keep_content", "requests", "Older ones keep their numbers but lose their text."));
  document.getElementById("adv-fields").replaceChildren(
    numField("Engine port", "engine_port"), numField("Settings page port", "ui_port"),
    fixedField("Engine folder", "engine_dir", "Ratatosk runs the program in this folder, so it is changed only in settings.json on this machine."),
    fixedField("Data folder", "data_dir", "Changed only in settings.json on this machine."));
  const folders = document.getElementById("folder-list"); folders.replaceChildren();
  S.model_folders.forEach((f, i) => {
    const path = el("input", { type: "text", value: f.path, ariaLabel: "Model folder" });
    path.oninput = () => { f.path = path.value; updateBar(); };
    folders.append(el("div", { className: "frow" }, path, el("button", { type: "button", className: "rm", textContent: "×", ariaLabel: "Remove folder", onclick: () => { S.model_folders.splice(i, 1); drawFields(); updateBar(); } })));
  });
  document.getElementById("folder-count").textContent = S.model_folders.length;
  document.getElementById("raw").value = JSON.stringify(S, null, 2);
}

function applyRaw() {
  const err = document.getElementById("raw-err"); err.textContent = "";
  try { S = JSON.parse(document.getElementById("raw").value); } catch (e) { err.textContent = "That is not valid JSON."; return; }
  drawAll();
}

async function saveAll() {
  const msg = document.getElementById("save-msg"); msg.className = ""; msg.textContent = "";
  const res = await fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(S) });
  if (!res.ok) { msg.className = "err"; msg.textContent = (await res.json()).error; return; }
  S = await res.json(); S0 = JSON.stringify(S); drawAll(); msg.className = "ok"; msg.textContent = "Saved"; setTimeout(() => { msg.textContent = ""; }, 3000);
}

function discard() { S = JSON.parse(S0); openDoors.clear(); drawAll(); }

function drawAll() { drawDoors(); drawPriority(); drawModels(); drawFields(); updateBar(); }

async function loadProblems() {
  const list = await (await fetch("/api/problems")).json(), box = document.getElementById("prob-list");
  box.replaceChildren(...(list.length ? list.map(p => el("div", { className: "frow" },
      el("div", { className: "what" }, el("b", { textContent: p.where }), el("span", { className: "dim", textContent: p.message })),
      el("span", { className: "dim nowrap", title: p.ts + " UTC", textContent: ago(p.ts) })))
    : [el("p", { className: "dim", textContent: "Nothing has gone wrong since Ratatosk started." })]));
  document.getElementById("prob-clear").onclick = async () => { await fetch("/api/problems/clear", { method: "POST" }); loadProblems(); };
}

async function loadSettings() {
  S = await (await fetch("/api/settings")).json(); S0 = JSON.stringify(S);
  upd = await (await fetch("/api/update")).json();
  pollEngine(); loadProblems(); drawNotifySettings();
  await loadModels(); drawAll(); pollDownloads();
  if (window.tocSync) tocSync();  // the sections just got their real heights
}

async function clearText() {
  const res = await fetch("/api/history/clear-text", { method: "POST" });
  document.getElementById("clear-msg").textContent = res.ok ? "Cleared." : "Could not clear.";
}

function initSettings() {
  const add = document.getElementById("padd"), box = document.getElementById("psug");
  add.onfocus = add.onclick = add.oninput = showSuggestions;
  add.onblur = () => { box.hidden = true; };
  add.onkeydown = e => {
    if (e.key === "Escape") box.hidden = true;
    if (e.key === "Enter" && add.value.trim()) {
      e.preventDefault();
      if (!/^[0-9a-fA-F:.]+(\/\d+)?$/.test(add.value.trim())) { box.replaceChildren(el("li", { textContent: "Type an IP address (or range such as 192.168.1.0/24), or pick a suggestion." })); box.hidden = false; return; }
      setRules([...rules(), { client: add.value.trim() }]); add.value = ""; box.hidden = true;
    }
  };
  document.getElementById("add-door").onclick = addDoor;
  document.getElementById("skills-find").onclick = findSkills;
  initTune();
  document.getElementById("skills-close").onclick = () => { document.getElementById("skillsdlg").close(); drawDoors(); };
  document.getElementById("find-btn").onclick = findFiles;
  document.getElementById("add-folder").onclick = () => { S.model_folders.push({ path: "", label: "" }); drawFields(); updateBar(); };
  document.getElementById("raw-apply").onclick = applyRaw;
  document.getElementById("save-btn").onclick = saveAll;
  document.getElementById("discard-btn").onclick = discard;
  document.getElementById("clear-btn").onclick = clearText;
  document.querySelectorAll("#namedlg button[value=cancel], #deldlg button[value=cancel]").forEach(b => b.onclick = () => b.closest("dialog").close());
  document.querySelectorAll("dialog").forEach(d => d.addEventListener("click", e => { if (e.target === d) d.close(); }));  // a click on the backdrop lands on the dialog element itself
  initToc();
}

// ---------- side navigation: smooth jump, and a highlight that slides to the section in view
function initToc() {
  const toc = document.querySelector(".toc"), links = [...toc.querySelectorAll("a")];
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const pill = el("i", { className: "pill", ariaHidden: "true" }); toc.prepend(pill);
  const sections = links.map(a => document.querySelector(a.getAttribute("href")));
  let current = null;
  const mark = a => {
    if (a === current) return; current = a;
    links.forEach(l => l.classList.toggle("on", l === a));
    pill.style.transform = `translateY(${a.offsetTop}px)`; pill.style.height = a.offsetHeight + "px"; pill.style.opacity = 1;
  };
  const spy = () => {
    if (!toc.offsetParent) return;  // the Settings tab is not showing, so nothing has a position yet
    // the last section whose top has passed the upper third of the window
    let k = 0; sections.forEach((s, n) => { if (s.getBoundingClientRect().top < innerHeight / 3) k = n; });
    if (scrollY < 40) k = 0;  // at the very top it is always the first section, whatever has or has not loaded yet
    else if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) k = sections.length - 1;
    mark(links[k]);
  };
  links.forEach((a, n) => a.onclick = e => {
    e.preventDefault(); sections[n].scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "start" }); mark(a);
  });
  addEventListener("scroll", spy, { passive: true }); addEventListener("resize", () => { current = null; spy(); });
  window.tocSync = () => { current = null; spy(); };
  new ResizeObserver(() => spy()).observe(document.body);  // sections fill in after the tab opens and the data loads, which moves them without a scroll
  spy();
}
