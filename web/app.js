/* MOTOR · estúdio — lógica da SPA. Mesma origem que a API do motor (127.0.0.1:8790). */
"use strict";

const $  = (id) => document.getElementById(id);
const el = (sel) => document.querySelector(sel);
const fmt = (n, u = "") => (n == null || Number.isNaN(n) ? "—" : Math.round(n).toLocaleString("pt-BR") + u);

const state = { models: [], stats: null, jobs: [], lastJob: {}, ver: "0.1.0", loaded: "", generating: null, sending: false, genStart: 0 };

/* ----------------------------- API ----------------------------- */
async function api(path, opts = {}) {
  const r = await fetch(path, {
    method: opts.method || "GET",
    headers: opts.body ? { "Content-Type": "application/json" } : undefined,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  let data = null;
  try { data = await r.json(); } catch { /* não-JSON */ }
  if (!r.ok && (!data || !data.error)) throw new Error(`HTTP ${r.status}`);
  return data;
}
async function pingHealth() {
  try {
    const h = await api("/health");
    state.ver = h.motor || state.ver;
    state.loaded = h.loaded ? "1" : "";
    $("healthPill").dataset.state = "ok";
    $("healthText").textContent = "motor online";
    $("miniVer").textContent = "v" + state.ver;
    return true;
  } catch {
    $("healthPill").dataset.state = "err";
    $("healthText").textContent = "motor offline";
    return false;
  }
}

/* --------------------------- modelos --------------------------- */
async function loadModels() {
  try { state.models = (await api("/v1/models")).models || []; } catch { state.models = []; }
  renderModelsTable();
  renderModelStrip();
  fillModelSelects();
}
function modelById(id) { return state.models.find((m) => m.id === id); }

function renderModelsTable() {
  const tb = $("modelsTable").querySelector("tbody");
  if (!tb) return;
  tb.innerHTML = state.models.map((m) => {
    const loaded = state.loaded === m.id;
    return `<tr>
      <td><strong>${m.id}</strong>${loaded ? ' <span class="tag">carregado</span>' : ""}<div class="fam sm muted">${m.note || ""}</div></td>
      <td class="fam">${m.family}</td>
      <td class="${m.present ? "present" : "absent"}">${m.present ? "presente" : "ausente"}</td>
      <td class="ram">${fmt(m.need_ram_mb, " MB")}</td>
      <td class="ram">${m.need_vram_mb ? fmt(m.need_vram_mb, " MB") : "—"}</td>
      <td>${loaded ? '<span class="statchip ok">carregado</span>' : (m.present ? '<span class="statchip">disponível</span>' : '<span class="statchip erro">ausente</span>')}</td>
      <td><div class="row-actions">
        ${loaded
          ? `<button class="btn ghost sm" data-unload="${m.id}">descarregar</button>`
          : `<button class="btn ghost sm" data-load="${m.id}" ${m.present ? "" : "disabled"}>carregar</button>`}
      </div></td>
    </tr>`;
  }).join("");
}
function renderModelStrip() {
  const box = $("ovModels"); if (!box) return;
  $("ovModelsCount").textContent = `${state.models.filter(m=>m.present).length}/${state.models.length} presentes`;
  box.innerHTML = state.models.map((m) => {
    const loaded = state.loaded === m.id;
    const cls = ["mchip", loaded ? "loaded" : "", m.present ? "" : "absent"].join(" ");
    const st = loaded ? "lo" : m.present ? "ok" : "";
    return `<div class="${cls}">
      <span class="mid">${m.id}</span>
      <span class="mfam">${m.family}</span>
      <span class="state ${st}"><i class="d"></i>${loaded ? "carregado" : m.present ? "pronto" : "ausente"}</span>
    </div>`;
  }).join("");
}
function fillModelSelects() {
  const voice = state.models.filter((m) => m.family === "tts" || m.family === "tts-design");
  const music = state.models.filter((m) => m.family === "music");
  const opt = (m) => `<option value="${m.id}" ${m.present ? "" : "disabled"}>${m.id}${m.present ? "" : " (ausente)"}</option>`;
  /* O default tem de ser um modelo que o motor gera HOJE: minimax-music3 e
   * qwen3-tts carregam e listam tensores, mas ainda não têm caminho de geração
   * em C, e a API responderia "não implementado" no primeiro clique. */
  const pick = (el, list, want) => {
    if (!el) return;
    el.innerHTML = list.map(opt).join("") || "<option>nenhum</option>";
    if (list.some((m) => m.id === want && m.present)) el.value = want;
  };
  pick($("voiceModel"), voice, "voxcpm2");
  pick($("musicModel"), music, "ace-step-xl");
}

/* ---------------------------- stats ---------------------------- */
async function loadStats() {
  try { state.stats = await api("/v1/stats"); } catch { state.stats = null; return; }
  renderStats();
  renderOverview();
}
function pct(used, total) { return total > 0 ? Math.min(100, (used / total) * 100) : 0; }

function renderOverview() {
  const s = state.stats; if (!s) return;
  const ram = s.ram || {}, vr = s.vram || {};
  $("ovMotor").textContent = "v" + state.ver;
  $("ovUptime").textContent = "uptime " + Math.round(s.uptime_s || 0) + "s";
  $("ovLoaded").textContent = s.loaded || "—";
  $("ovLoadedSub").textContent = s.loaded ? "carregado no motor" : "nenhum modelo";
  $("ovRam").textContent = fmt(ram.available_mb, " MB");
  $("ovVram").textContent = vr.free_mb != null && vr.free_mb >= 0 ? fmt(vr.free_mb, " MB") : "sem GPU";
  if ($("ovRamBar")) $("ovRamBar").style.width = pct(ram.total_mb - ram.available_mb, ram.total_mb) + "%";
  if ($("ovVramBar")) $("ovVramBar").style.width = (vr.total_mb > 0 ? pct(vr.total_mb - vr.free_mb, vr.total_mb) : 0) + "%";
  $("miniRam").textContent = "RAM " + fmt(ram.available_mb, "MB");
  $("miniVram").textContent = vr.total_mb > 0 ? "VRAM " + fmt(vr.free_mb, "MB") : "VRAM —";
}
function renderStats() {
  const s = state.stats; if (!s) return;
  const ram = s.ram || {}, vr = s.vram || {}, d = s.disk || {}, c = s.cache || {};
  $("rsRamUse").textContent = fmt(ram.rss_mb, " MB") + " RSS";
  $("rsRamAvailV").textContent = fmt(ram.available_mb, " MB");
  if ($("rsRamAvail")) $("rsRamAvail").style.width = pct(ram.total_mb - ram.available_mb, ram.total_mb) + "%";
  $("rsRamKv").innerHTML = [
    ["total", fmt(ram.total_mb, " MB")], ["disponível", fmt(ram.available_mb, " MB")],
    ["orçamento", ram.budget_mb ? fmt(ram.budget_mb, " MB") : "sem teto"],
    ["reservado", fmt(ram.reserved_mb, " MB")], ["RSS motor", fmt(ram.rss_mb, " MB")],
  ].map(([k, v]) => `<li><span>${k}</span><span>${v}</span></li>`).join("");

  $("rsVramUse").textContent = vr.total_mb > 0 ? fmt(vr.total_mb - vr.free_mb, " MB") + " em uso" : "sem GPU";
  $("rsVramFreeV").textContent = vr.total_mb > 0 ? fmt(vr.free_mb, " MB") : "—";
  if ($("rsVramFree")) $("rsVramFree").style.width = (vr.total_mb > 0 ? pct(vr.total_mb - vr.free_mb, vr.total_mb) : 0) + "%";
  $("rsVramKv").innerHTML = (vr.total_mb > 0 ? [
    ["total", fmt(vr.total_mb, " MB")], ["livre", fmt(vr.free_mb, " MB")],
    ["orçamento", vr.budget_mb ? fmt(vr.budget_mb, " MB") : "sem teto"], ["reservado", fmt(vr.reserved_mb, " MB")],
  ] : [["GPU", "não detectada"]]).map(([k, v]) => `<li><span>${k}</span><span>${v}</span></li>`).join("");

  $("rsDiskUse").textContent = (d.avg_mbs ? d.avg_mbs.toFixed(0) : "0") + " MB/s médio";
  $("rsCacheUsedV").textContent = fmt(c.used_mb, " MB");
  if ($("rsCacheUsed")) $("rsCacheUsed").style.width = pct(c.used_mb, c.peak_mb || c.used_mb || 1) + "%";
  $("rsDiskKv").innerHTML = [
    ["orçamento disco", d.budget_mbs ? fmt(d.budget_mbs, " MB/s") : "sem limite"],
    ["média disco", (d.avg_mbs ? d.avg_mbs.toFixed(1) : "0") + " MB/s"],
    ["lidos", fmt(d.charged_bytes ? d.charged_bytes / 1048576 : 0, " MB")],
    ["cache slots", c.slots + ""], ["cache pico", fmt(c.peak_mb, " MB")],
    ["hits/miss", `${c.hits}/${c.misses}`],
  ].map(([k, v]) => `<li><span>${k}</span><span>${v}</span></li>`).join("");
}

/* ----------------------------- jobs ---------------------------- */
async function loadJobs() {
  try { state.jobs = (await api("/v1/jobs")).jobs || []; } catch { state.jobs = []; }
  renderJobs();
  renderOverviewJobs();
  syncBusyUI();
}

/* Um job de cada vez: banner fixo + os dois botões travados. */
function syncBusyUI() {
  const busy = state.jobs.find((j) => j.status === "rodando") || null;
  state.generating = busy ? busy.id : null;
  const banner = $("genBanner");
  if (busy) {
    if (!state.genStart) state.genStart = Date.now();
    const s = Math.round((Date.now() - state.genStart) / 1000);
    $("genBannerText").textContent = `gerando #${busy.id} · ${busy.model} · ${s}s`;
    banner.hidden = false;
  } else {
    state.genStart = 0;
    banner.hidden = true;
  }
  const blocked = !!busy || state.sending;
  if ($("voiceGo")) $("voiceGo").disabled = blocked;
  if ($("musicGo")) $("musicGo").disabled = blocked;
}
function jobStatusClass(st) { return st === "ok" ? "ok" : st === "erro" ? "erro" : "rodando"; }
function renderJobs() {
  const box = $("jobsTable"); if (!box) return;
  const running = state.jobs.filter((j) => j.status === "rodando").length;
  const badge = $("jobsBadge");
  if (running > 0) { badge.hidden = false; badge.textContent = running; } else { badge.hidden = true; }
  if (!state.jobs.length) { box.innerHTML = '<div class="empty">Nenhum job ainda.</div>'; return; }
  box.innerHTML = `<div class="jobrow" style="opacity:.6;font-size:.7rem">
      <span>#</span><span>modelo</span><span>status</span><span>tempo</span><span>quadros</span><span>saída</span></div>` +
    state.jobs.slice().reverse().map((j) => `<div class="jobrow">
      <span class="jid">#${j.id}</span>
      <span class="jmodel">${j.model}</span>
      <span class="statchip ${jobStatusClass(j.status)}">${j.status}</span>
      <span class="jtime">${j.secs ? j.secs.toFixed(1) + "s" : "—"}</span>
      <span class="jtime">${j.frames || "—"}</span>
      <span class="jout" title="${j.out}">${j.out}${j.err ? " · " + j.err : ""}</span>
    </div>`).join("");
}
function renderOverviewJobs() {
  const box = $("ovJobs"); if (!box) return;
  const recent = state.jobs.slice(-4).reverse();
  if (!recent.length) { box.innerHTML = '<div class="empty">Nenhum job ainda.</div>'; return; }
  box.innerHTML = recent.map((j) => `<div class="jobrow">
      <span class="jid">#${j.id}</span><span class="jmodel">${j.model}</span>
      <span class="statchip ${jobStatusClass(j.status)}">${j.status}</span>
      <span class="jtime">${j.secs ? j.secs.toFixed(1) + "s" : "—"}</span></div>`).join("");
}

/* -------------------------- geração ---------------------------- */
async function startJob(kind, body, onDone) {
  if (state.generating) {
    toast(`já existe uma geração em andamento (job #${state.generating})`, "err");
    return;
  }
  const hint = $(kind + "Hint");
  const go = $(kind + "Go");
  state.sending = true;
  go.disabled = true; go.classList.add("loading");
  hint.textContent = "enviando…";
  try {
    const r = await api("/v1/" + (kind === "voice" ? "tts" : kind === "music" ? "music" : "musetalk"),
      { method: "POST", body });
    const t0 = Date.now();
    hint.textContent = "job #" + r.job + " na fila…";
    const job = await waitForJob(r.job, 600, (j) => {
      const s = Math.round((Date.now() - t0) / 1000);
      hint.textContent = `job #${r.job} · ${j.status} · ${s}s`;
    });
    if (job.status === "erro") throw new Error(job.err || "falha no job");
    hint.textContent = "ok em " + (job.secs ? job.secs.toFixed(1) + "s" : "—") + (r.backend ? " · " + r.backend : "");
    onDone(job, r);
  } catch (e) {
    hint.textContent = "";
    toast(e.message || "erro", "err");
  } finally {
    state.sending = false;
    go.classList.remove("loading");
    syncBusyUI();
  }
}
async function waitForJob(id, timeout = 600, onTick) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout * 1000) {
    await loadJobs();
    const j = state.jobs.find((x) => x.id === id);
    if (j && onTick) onTick(j);
    if (j && j.status !== "rodando") return j;
    await sleep(1200);
  }
  throw new Error("tempo esgotado aguardando o job");
}

async function genVoice() {
  const text = $("voiceText").value.trim();
  if (!text) return toast("digite um texto", "err");
  $("voiceChars").textContent = text.length + " car.";
  const model = $("voiceModel").value;
  await startJob("voice", { text, model }, async (job) => {
    $("voicePlayer").dataset.empty = "false";
    const url = `/v1/audio?id=${job.id}`;
    $("voiceAudio").src = url;
    $("voiceDl").href = url; $("voiceDl").download = "voz.wav"; $("voiceDl").hidden = false;
    $("voiceInfo").textContent = `${model} · ${job.frames || 0} quadros · ${job.secs ? job.secs.toFixed(1) + "s" : ""}`;
    drawWave(url, $("voiceWave"), $("voiceAudio")).catch(() => { $("voiceWave").innerHTML = ""; });
  });
}
async function genMusic() {
  const caption = $("musicCaption").value.trim();
  if (!caption) return toast("digite um prompt", "err");
  const model = $("musicModel").value;
  const lyrics = $("musicLyrics").value;
  await startJob("music", {
    caption, lyrics, model,
    dur: parseInt($("musicDur").value, 10),
    steps: parseInt($("musicSteps").value, 10),
  }, async (job) => {
    $("musicPlayer").dataset.empty = "false";
    const url = `/v1/audio?id=${job.id}`;
    $("musicAudio").src = url;
    $("musicDl").href = url; $("musicDl").download = "musica.wav"; $("musicDl").hidden = false;
    $("musicInfo").textContent = `${model} · ${job.frames || 0} quadros · ${job.secs ? job.secs.toFixed(1) + "s" : ""}`;
    drawWave(url, $("musicWave"), $("musicAudio")).catch(() => { $("musicWave").innerHTML = ""; });
  });
}
async function genLip() {
  const v = $("lipVideo").value, a = $("lipAudio").value;
  if (!v || !a) return toast("escolha vídeo e áudio", "err");
  $("lipHint").textContent = "MuseTalk em construção (stage 4). O endpoint ainda não está ligado.";
  toast("Lip-sync: pipeline em construção", "err");
}

/* waveform real (Web Audio) */
async function drawWave(url, box, audioEl) {
  if (!box) return;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  const res = await fetch(url); const buf = await res.arrayBuffer();
  const aud = await ctx.decodeAudioData(buf);
  const ch = aud.getChannelData(0);
  const N = 120, step = Math.max(1, Math.floor(ch.length / N));
  const bars = [];
  for (let i = 0; i < N; i++) { let mx = 0; for (let j = 0; j < step; j++) { const vv = Math.abs(ch[i * step + j] || 0); if (vv > mx) mx = vv; } bars.push(mx); }
  const mx = Math.max(...bars, 1e-4);
  box.innerHTML = "";
  bars.forEach((v) => { const b = document.createElement("div"); b.className = "wbar"; b.style.height = Math.max(4, (v / mx) * 100) + "%"; box.appendChild(b); });
  const upd = () => { const p = audioEl.duration ? audioEl.currentTime / audioEl.duration : 0; const n = Math.floor(p * N); [...box.children].forEach((c, i) => c.classList.toggle("played", i < n)); };
  audioEl.addEventListener("timeupdate", upd);
}

/* --------------------------- modelos ações --------------------------- */
async function loadModel(id) { toast("carregando " + id + "…"); try { const r = await api("/v1/load", { method: "POST", body: { model: id } }); toast("carregado: " + (r.arch || id) + " · " + (r.tensors || 0) + " tensores", "ok"); } catch (e) { toast(e.message, "err"); } finally { await Promise.all([loadModels(), loadStats()]); } }
async function unloadModel() { try { await api("/v1/unload", { method: "POST" }); toast("descarregado", "ok"); } catch (e) { toast(e.message, "err"); } finally { await Promise.all([loadModels(), loadStats()]); } }

/* --------------------------- utils --------------------------- */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let toastT;
function toast(msg, kind = "") {
  const t = $("toast"); t.textContent = msg; t.className = "toast show " + kind; t.hidden = false;
  clearTimeout(toastT); toastT = setTimeout(() => { t.className = "toast " + kind; }, 2600);
}
function setRoute(r) {
  document.body.dataset.route = r;
  document.querySelectorAll(".navitem").forEach((n) => n.classList.toggle("is-active", n.dataset.route === r));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("is-active", v.dataset.view === r));
  window.scrollTo(0, 0);
}

/* --------------------------- init --------------------------- */
function wireEvents() {
  window.addEventListener("hashchange", () => setRoute(location.hash.slice(1) || "painel"));
  $("btnRefresh").addEventListener("click", () => Promise.all([loadModels(), loadStats(), loadJobs()]));

  // voz
  $("voiceText").addEventListener("input", () => $("voiceChars").textContent = $("voiceText").value.length + " car.");
  $("voiceNgen").addEventListener("input", (e) => $("voiceNgenVal").textContent = e.target.value);
  $("voiceSteps").addEventListener("input", (e) => $("voiceStepsVal").textContent = e.target.value);
  $("voiceGo").addEventListener("click", genVoice);

  // música
  $("musicDur").addEventListener("input", (e) => $("musicDurVal").textContent = e.target.value + "s");
  $("musicSteps").addEventListener("input", (e) => $("musicStepsVal").textContent = e.target.value);
  $("musicGo").addEventListener("click", genMusic);

  // lip
  $("lipGo").addEventListener("click", genLip);
  // imagem
  $("imgGo").addEventListener("click", genImg);

  // tabela de modelos (event delegation)
  $("modelsTable").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.load) loadModel(b.dataset.load);
    if (b.dataset.unload) unloadModel();
  });
}

async function loop() {
  await pingHealth();
  await Promise.all([loadModels(), loadStats(), loadJobs()]);
  setInterval(loadStats, 3000);
  setInterval(loadJobs, 2000);
  setInterval(pingHealth, 10000);
}

setRoute(location.hash.slice(1) || "painel");
wireEvents();
loop();

async function genImg() {
  const prompt = $("imgPrompt").value.trim();
  if (!prompt) return toast("digite um prompt", "err");
  const seed = parseInt($("imgSeed").value, 10) || 42;
  const go = $("imgGo"); const hint = $("imgHint");
  go.disabled = true; go.classList.add("loading");
  hint.textContent = "enviando…";
  try {
    const r = await api("/v1/ming", { method: "POST", body: { prompt, seed } });
    hint.textContent = "pronto!";
    const img = $("imgOut");
    img.src = r.imagem + "?t=" + Date.now();
    img.hidden = false;
    const dl = $("imgDl");
    dl.href = r.imagem; dl.download = "ming.png"; dl.hidden = false;
  } catch (e) {
    hint.textContent = "erro: " + (e.message || e);
  } finally {
    go.disabled = false; go.classList.remove("loading");
  }
}
