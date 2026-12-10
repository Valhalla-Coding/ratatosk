// Notifications: what changed between two /api/status readings, shown as a toast on the page or, when the page is
// in the background and the browser allows it, as a desktop notification. Choices are kept in this browser only.
const NOTE_KINDS = [
  ["done", "Finished requests", "any door", true],
  ["queue", "New in line", "and what it waits for", false],
  ["model", "Model loads", "loaded or unloaded", false],
  ["bench", "Benchmarks", "finished, failed or paused", true],
  ["update", "Updates", "Ratatosk and llama.cpp", true],
  ["limit", "Hit a wall", "a reply ran out of room", true],
  ["error", "Errors", "failed and dropped requests", true],
  ["problem", "Background problems", "as under Problems", true],
  ["full", "Running low", "RAM over 90 %, disk under 10 GB", true],
];
const NOTE_KEY = "ratatosk.notify";
const notePrefs = () => ({ on: true, min_seconds: 20, ...Object.fromEntries(NOTE_KINDS.map(([k, , , on]) => [k, on])),
  ...JSON.parse(localStorage.getItem(NOTE_KEY) || "{}") });
const setNotePref = (key, value) => localStorage.setItem(NOTE_KEY, JSON.stringify({ ...notePrefs(), [key]: value }));
const canDesktop = () => "Notification" in window && window.isSecureContext;

function notify(kind, title, body = "", level = "info") {
  const p = notePrefs();
  if (kind !== "test" && (!p.on || !p[kind])) return;
  if (document.hidden && canDesktop() && Notification.permission === "granted") {
    // the tag makes two open Ratatosk tabs show one notification, not two
    new Notification(title, { body, icon: "/static/favicon.ico", tag: kind + ":" + title + ":" + body });
    return;
  }
  const box = el("div", { className: "toast " + level, role: level === "bad" ? "alert" : "status" },
    el("b", { textContent: title }), body ? el("span", { textContent: body }) : null,
    el("button", { type: "button", className: "x", textContent: "×", ariaLabel: "Close", onclick: () => box.remove() }));
  const stack = $("toasts");
  stack.append(box);
  while (stack.children.length > 5) stack.firstChild.remove();
  const close = () => setTimeout(() => box.remove(), level === "bad" ? 15000 : 7000);
  if (document.hidden) document.addEventListener("visibilitychange", close, { once: true }); else close();  // the clock starts once you can see it
}

const ordinal = n => n + (["th", "st", "nd", "rd"][(n % 100 > 10 && n % 100 < 14) ? 0 : n % 10] || "th");
const jobWhat = j => j.name.startsWith("llm:") ? j.name.slice(4) : j.name === "image" ? "a picture"
  : j.name.startsWith("tune:") ? "a benchmark of " + j.name.slice(5) : null;  // others are Ratatosk's own housekeeping
const doorOf = (d, j) => (d.doors || {})[j.door]?.name;
let lastStatus = null;
const warnedAt = {};
const once = (key, f) => { if (Date.now() - (warnedAt[key] || 0) > 30 * 60000) { warnedAt[key] = Date.now(); f(); } };  // a reading that hovers around a limit warns once per half hour

// Called with every status reading; the first one only sets the starting point.
function noticeChanges(d) {
  const was = lastStatus;
  lastStatus = d;
  if (!was) return;
  const p = notePrefs();

  const seen = Math.max(0, ...(was.recent || []).map(r => r.id));
  const fresh = (d.recent || []).filter(r => r.id > seen).reverse();
  for (const r of fresh.slice(-4)) {
    const door = doorNames[r.route] || "Port " + r.route;
    if (r.status === "ok") {
      if (r.seconds < p.min_seconds) continue;
      notify("done", door + " finished", r.profile === "image" ? "Picture ready after " + secs(r.seconds) + "."
        : `${r.model} wrote ${(r.gen_tokens || 0).toLocaleString("sv-SE")} tokens in ${secs(r.seconds)}` + (r.tokens_per_second ? ` (${fmt(r.tokens_per_second)} tokens/s).` : "."));
    } else if (r.status === "limit") {
      const who = [r.client, (r.user_agent || "").split("/")[0]].filter(Boolean).join(" · ") || door;
      const raised = /next request gets/.test(r.error || "");
      notify("limit", `Hit a wall with ${who}` + (raised ? ": raised the roof" : ": the roof can't go higher"),
        `${r.model} ${r.error}.` + (raised ? " Send it again." : " Shorten the conversation, or turn thinking down."), raised ? "warn" : "bad");
    } else if (r.status === "dropped" || r.status === "error") {
      notify("error", `${door}: ${r.status === "dropped" ? "request dropped" : "request failed"}`, r.error || "", "bad");
    }
  }

  const before = new Set((was.queue?.jobs || []).map(j => j.id)), jobs = d.queue?.jobs || [];
  const running = jobs.find(j => j.state === "running"), waiting = jobs.filter(j => j.state === "waiting");
  for (const j of waiting) {
    const what = jobWhat(j);
    if (before.has(j.id) || !what) continue;
    const place = waiting.indexOf(j) + 1, ahead = running && jobWhat(running);
    notify("queue", "In line: " + what + (doorOf(d, j) ? " for " + doorOf(d, j) : ""),
      ordinal(place) + " in line" + (ahead ? ", waiting for " + ahead + " to finish" : "") + (j.who ? " · from " + j.who : "") + ".");
  }

  const wasModel = was.engine?.model, model = d.engine?.model;
  if (model && model !== wasModel) notify("model", "Loaded " + model, d.engine.ctx.toLocaleString("sv-SE") + " tokens of context.");
  else if (wasModel && !model) notify("model", "Unloaded " + wasModel, "The GPU is free.");

  const ids = new Set(jobs.map(j => j.id));
  for (const j of (was.queue?.jobs || []).filter(j => j.name.startsWith("tune:") && j.state === "running" && !ids.has(j.id))) benchDone(j.name.slice(5));

  if (d.update?.state === "available" && was.update?.state !== "available")
    notify("update", "Ratatosk update available", (d.update.latest?.title || d.update.message || "") + " Install it under Settings › Updates.");
  if (was.build && d.build && d.build !== was.build) notify("update", "Ratatosk updated to " + d.build, "Reload this page to get the new page too.");
  const eng = d.engine_update, wasEng = was.engine_update;
  if (eng?.state === "available" && wasEng?.state !== "available") notify("update", "New engine available", (eng.message || "") + " Install it under Settings › Updates.");
  if (eng?.installed?.tag && wasEng?.installed?.tag && eng.installed.tag !== wasEng.installed.tag)
    notify("update", "Engine updated to llama.cpp " + eng.installed.tag, eng.installed.build || "");

  if ((d.problems || 0) > (was.problems || 0)) fetch("/api/problems").then(r => r.json())
    .then(list => list.slice(0, d.problems - (was.problems || 0)).forEach(x => notify("problem", "Problem: " + x.where, x.message, "bad")));

  const ramFull = m => m && m.ram.used / m.ram.total > 0.9;
  if (ramFull(d.machine) && !ramFull(was.machine)) once("ram", () =>
    notify("full", "RAM almost full", gb(d.machine.ram.used) + " of " + gb(d.machine.ram.total) + " in use. Models may slow down or fail to load.", "warn"));
  const low = m => new Set((m?.disks || []).filter(k => k.free < 10 * 2 ** 30).map(k => k.folders[0]));
  const wasLow = low(was.machine);
  for (const k of (d.machine?.disks || []).filter(k => low(d.machine).has(k.folders[0]) && !wasLow.has(k.folders[0])))
    once("disk:" + k.folders[0], () => notify("full", "Disk almost full", k.folders[0] + ": " + gb(k.free) + " free. Downloads and logs need room.", "warn"));
}

async function benchDone(model) {
  const t = await (await fetch("/api/tune")).json();
  const mine = (t.results || []).filter(r => r.model === model);
  const best = mine.flatMap(r => r.candidates || []).filter(c => !c.error && c.gen_ps).sort((a, b) => b.gen_ps - a.gen_ps)[0];
  const failed = mine.find(r => r.state === "error");
  if (best) notify("bench", "Benchmark of " + model + " finished", "Best: " + fmt(best.gen_ps) + " tokens/s with " + best.name + ".");
  else if (failed) notify("bench", "Benchmark of " + model + " failed", failed.message || "", "bad");
  else notify("bench", "Benchmark of " + model + " paused", "A request came in; it carries on when the GPU is quiet.");
}

// The Settings card. Changes apply at once: there is nothing to save on the server.
function drawNotifySettings() {
  const p = notePrefs(), box = $("notify-fields");
  const check = (key, label, hint) => {
    const input = el("input", { type: "checkbox", checked: !!p[key], ariaLabel: label });
    input.onchange = () => { setNotePref(key, input.checked); drawNotifySettings(); };
    return el("div", { className: "frow" }, el("div", { className: "what" }, el("b", { textContent: label }), hint ? el("span", { className: "dim", textContent: hint }) : null), input);
  };
  const desk = el("div", { className: "frow" });
  const deskText = !canDesktop() ? "This address cannot show desktop notifications: browsers allow them only on https or on localhost. " +
      "Open Ratatosk as http://localhost:" + location.port + " on its own machine to get them; toasts on this page still work."
    : Notification.permission === "granted" ? "Allowed. When this tab is in the background, notifications go to your desktop."
    : Notification.permission === "denied" ? "Blocked for this site. Allow notifications in the browser's site settings (the icon left of the address)."
    : "Not asked yet. Without it, notifications only show on this page.";
  desk.append(el("div", { className: "what" }, el("b", { textContent: "Desktop notifications" }), el("span", { className: "dim", textContent: deskText })),
    canDesktop() && Notification.permission === "default"
      ? el("button", { type: "button", className: "small", textContent: "Allow", onclick: async () => { await Notification.requestPermission(); drawNotifySettings(); } }) : "");
  const min = el("input", { type: "number", min: 0, value: p.min_seconds, ariaLabel: "Only requests that took at least this many seconds",
    title: "Apps like opencode send many short requests; 0 tells about every one." });
  min.onchange = () => setNotePref("min_seconds", Math.max(0, +min.value || 0));
  const kinds = el("div", { className: "notelist", role: "group", ariaLabel: "What to tell about" }, ...NOTE_KINDS.map(([k, label, hint]) => {
    const input = el("input", { type: "checkbox", checked: !!p[k] });
    input.onchange = () => setNotePref(k, input.checked);
    return el("label", { className: "noteitem" }, input, el("span", {}, label, el("small", { className: "dim", textContent: " · " + hint }),
      k === "done" ? el("small", { className: "dim nowrap" }, ", if ≥ ", min, " s") : null));
  }));
  box.replaceChildren(check("on", "Show notifications", "Shown while a Ratatosk page is open somewhere in this browser."), desk,
    ...(p.on ? [kinds] : []),
    el("p", {}, el("button", { type: "button", className: "small", textContent: "Send a test", onclick: () => setTimeout(() => notify("test", "Test from Ratatosk", "This is how a notification looks."), 3000) }),
      " ", el("small", { className: "dim", textContent: "It comes after 3 s: switch to another tab to see a desktop one." })));
}
