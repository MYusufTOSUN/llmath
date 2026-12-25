"use strict";
{
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (x, d = 1) => Number(x).toFixed(d).replace(".", ",").replace(/,0+$/, "");
const pct = (s) => (s.n ? "%" + num((100 * s.k) / s.n) : "—");
const getJSON = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(r.status); return r.json(); };
const TICK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" aria-hidden="true"><path d="M4 13l5 6L20 5"/></svg>';
const QUERY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" aria-hidden="true"><path d="M7 8a5 5 0 1 1 7 4.6c-1.6.8-2 1.6-2 3.4M12 21v.1"/></svg>';

/* --- metin ve formül --------------------------------------------------- */
const MATH = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$((?!\s)[^$\n]+?(?<!\s)(?=\$(?!\d))|[^$\n]*\\[a-zA-Z,][^$\n]*)\$|(\\boxed\{(?:[^{}]|\{[^{}]*\})*\})/g;
const tex = (code, display) => { try { return katex.renderToString(code.trim(), { displayMode: display, throwOnError: false, strict: "ignore" }); } catch { return esc(code); } };
const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
function rich(text) {
  const slots = [];
  const kept = text.replace(MATH, (_, a, b, c, d, e) => {
    slots.push(tex(a ?? b ?? c ?? d ?? e, a !== undefined || b !== undefined));
    return `\u0001${slots.length - 1}\u0002`;
  });
  let list = "";
  const html = kept.split("\n").map((line) => {
    const head = line.match(/^\s*#{1,6}\s+(.*)/), item = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)/);
    if (/^\s*(---+|===+)\s*$/.test(line)) return "";
    const bullet = item && /^\s*[-*•]/.test(line);
    const open = bullet && !list ? "<ul>" : "", close = !bullet && list ? "</ul>" : "";
    list = bullet ? "ul" : "";
    if (head) return close + `<h3>${inline(head[1])}</h3>`;
    if (bullet) return open + `<li>${inline(item[1])}</li>`;
    return close + (line.trim() ? inline(line) + "<br>" : "");
  }).join("") + (list ? "</ul>" : "");
  return html.replace(/(<br>)+$/, "").replace(/\u0001(\d+)\u0002/g, (_, i) => slots[i]);
}
/* llmath.taxonomy.solution_steps ile aynı bölme; denetim sonuçları bu adım numaralarını kullanır */
function steps(text) {
  const parts = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  if (parts.length <= 1) return text.split(/\r?\n/).filter((l) => l.trim());
  const out = []; let now = "";
  for (const part of parts) {
    now = now ? now + "\n\n" + part : part;
    if (now.split("\\[").length <= now.split("\\]").length && (now.split("$$").length - 1) % 2 === 0) { out.push(now); now = ""; }
  }
  return now ? [...out, now] : out;
}
function solution(text, checks = []) {
  return steps(text).map((step, i) => {
    const mine = checks.filter((c) => c.step === i + 1), bad = mine.filter((c) => !c.ok);
    const mark = bad.length ? bad.map((c) => `<span class="mark bad">✗ ${esc(c.text)} tutmuyor, doğrusu ${esc(c.expected)}</span>`).join("")
      : mine.length ? `<span class="mark">✓ ${mine.length === 1 ? "hesap" : mine.length + " hesap"} doğru</span>` : "";
    return `<div class="step">${rich(step)}${mark}</div>`;
  }).join("");
}
function code(source, split = []) {
  let html = esc(source || "");
  for (const s of split) {
    const [a, b] = s.split(" → ")[0].split(",");
    html = html.replace(new RegExp(`(?<=\\(\\s*)${a}\\s*,\\s*${b}(?=\\s*\\))`, "g"), "<mark>$&</mark>");
  }
  return `<pre>${html}</pre>`;
}
/* 6633/100 → 66,33; 5/3 olduğu gibi kalır */
function plain(value) {
  const f = String(value).match(/^(-?\d+)\/(\d+)$/), x = f && f[1] / f[2];
  return (f && Math.abs(x * 100 - Math.round(x * 100)) < 1e-9 ? String(+x.toFixed(2)) : String(value)).replace(/^(-?\d+)\.(\d+)$/, "$1,$2");
}
/* "5/2" ve LaTeX cevapları formül olarak, düz metni olduğu gibi göster */
function answer(value) {
  if (value == null) return "—";
  const v = String(value).replace(/^\$|\$$/g, "");
  const frac = v.match(/^(-?)(\d+)\/(\d+)$/);
  if (frac) return tex(`${frac[1]}\\frac{${frac[2]}}{${frac[3]}}`);
  if (/[\\^_{}]/.test(v)) return tex(v);
  return esc(/^-?\d+\.\d+$/.test(v) ? v.replace(".", ",") : v);
}

/* --- canlı akış --------------------------------------------------------- */
let running = null;
async function stream(url, body, onEvent) {
  running = new AbortController();
  const reply = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: running.signal });
  if (!reply.ok) { let d; try { d = (await reply.json()).detail; } catch { /* metin değil */ } throw new Error(typeof d === "string" ? d : "Sunucu isteği kabul etmedi."); }
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (rest + value).split("\n"); rest = lines.pop();
    for (const line of lines) if (line) onEvent(JSON.parse(line));
  }
}
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function replay(events, onEvent) {
  running = new AbortController(); const { signal } = running;
  for (const e of events) {
    if (signal.aborted) throw new DOMException("", "AbortError");
    onEvent(e); await wait(e.type === "token" ? 28 : 260);
  }
}
/* Yazılan metni saniyede birkaç kez çizer; her parçada formül çizmek yavaştır */
function painter(node, draw) {
  let text = "", due = 0;
  const paint = () => { due = 0; node.innerHTML = draw(text); node.classList.add("cursor"); };
  return { add(t) { text += t; due ||= setTimeout(paint, 90); }, reset() { text = ""; }, end(html) { clearTimeout(due); due = 0; node.classList.remove("cursor"); if (html !== undefined) node.innerHTML = html; }, get text() { return text; } };
}

/* --- Çöz ---------------------------------------------------------------- */
const STAGES = [["guard", "Sayılar"], ["cot", "Adım adım"], ["pot", "Program"], ["deep", "Derin düşünme"], ["check", "Hesap denetimi"]];
let status = { live: false, models: [], topics: [] }, examples = [];
function track(state) {
  $("track").innerHTML = STAGES.filter(([k]) => k !== "deep" || state.deep).map(([k, name]) => `<li class="${state[k]?.[0] || ""}">${name}${state[k]?.[1] ? ` · ${esc(state[k][1])}` : ""}</li>`).join("");
}
function busy(on) { $("solve").textContent = on ? "Durdur" : "Çöz"; $("solve").classList.toggle("stop", on); $("trap-run").disabled = on || !status.live; }
const seconds = (s) => `${num(s)} sn`;

async function run(question, recorded, still = false) {
  const state = {}, texts = { cot: "", deep: "" }, think = { deep: "", cot: "" };
  $("empty").hidden = !still; $("work").hidden = false; $("verdict").hidden = true; $("deep-box").hidden = true; $("notice").hidden = true;
  for (const id of ["cot", "pot", "deep"]) { $(id).innerHTML = '<p class="small">Sırası bekleniyor.</p>'; $(id).classList.remove("cursor"); }
  const paint = { cot: painter($("cot"), (t) => solution(t)), deep: painter($("deep"), (t) => (think.deep ? `<div class="thinking"><span>${esc(think.deep.slice(-600))}</span></div>` : "") + solution(t)), pot: painter($("pot"), (t) => `<pre>${esc(t.replace(/^```(?:python|py)?\s*|```\s*$/g, ""))}</pre>`) };
  let program = null;
  const handle = (e) => {
    if (e.type === "queue") note("Başka bir soru çözülüyor, sıra bekleniyor.");
    else if (e.type === "error") throw new Error(e.message);
    else if (e.type === "token") {
      if (e.kind === "thinking") { think[e.stage] += e.text; paint[e.stage].add(""); }
      else paint[e.stage].add(e.text);
    } else if (e.type === "retry") { paint.pot.reset(); state.pot = ["now", `düzeltiliyor (${e.round})`]; track(state); }
    else if (e.type === "run") { state.pot = ["now", "çalışıyor"]; track(state); }
    else if (e.type === "stage") {
      $("notice").hidden = true;
      if (e.stage === "guard") state.guard = ["done", !e.on ? "koruma kapalı" : e.changes.length ? e.changes.map((c) => `${c.before} → ${c.after}`).slice(0, 3).join(", ") : "düzeltme gerekmedi"];
      else if (e.state === "start") { state[e.stage] = ["now"]; if (e.stage === "deep") $("deep-box").hidden = false; $(e.stage).innerHTML = e.stage === "deep" ? '<p class="small">İki yöntem uyuşmadı, model soruyu düşünerek yeniden çözüyor. Ekran kartı olmayan bilgisayarda birkaç dakika sürebilir.</p>' : ""; $(e.stage).classList.add("cursor"); }
      else if (e.stage === "check") state.check = [e.wrong ? "warn" : "done", e.checks.length ? (e.wrong ? `${e.wrong} hesap tutmadı` : `${e.checks.length} hesap doğru`) : "denetlenecek işlem yok"];
      else {
        state[e.stage] = [e.answer == null ? "warn" : "done", seconds(e.seconds)];
        if (e.stage === "pot") { program = e; paint.pot.end(programHTML(e)); }
        else { texts[e.stage] = paint[e.stage].text; paint[e.stage].end(solution(texts[e.stage]) + (e.cut ? '<p class="tag bad">Çıktı sınırına takıldı</p>' : "")); }
      }
      track(state);
    } else if (e.type === "result") {
      const o = e.outcome, shown = o.answer != null && o.votes[0] === "deep" ? "deep" : "cot";
      if (o.methods[shown]) paint[shown].end(solution(o.methods[shown].text, o.checks));
      verdict(o, recorded);
    }
  };
  track(state); busy(true);
  if (still) { recorded.events.forEach(handle); return busy(false); }
  $("work").scrollIntoView({ behavior: "smooth", block: "start" });
  try {
    if (recorded) await replay(recorded.events, handle);
    else await stream("app/solve", { text: question, guard: $("guard").checked, deep: $("think").checked, model: $("model").value || null }, handle);
  } catch (err) {
    for (const p of Object.values(paint)) p.end();
    note(err.name === "AbortError" ? "Çözüm durduruldu." : `Çözüm tamamlanamadı: ${err.message}`);
    for (const k in state) if (state[k][0] === "now") state[k] = ["warn", "durdu"];
    track(state);
  } finally { running = null; busy(false); }
}
const programHTML = (e) => e.code ? code(e.code, e.split) + `<p class="out">Çıktı: <b>${esc(e.stdout?.trim().split("\n").pop() || "yok")}</b>${e.rounds ? `<span class="tag">${e.rounds} kez düzeltildi</span>` : ""}</p>`
  + repaired(e) + (e.split?.length ? `<p class="tag bad">Virgül bölündü: ${esc(e.split.join(", "))}</p>` : "") + (e.error ? `<p class="small">${esc(e.error.trim().split("\n").pop())}</p>` : "")
  : '<p class="small">Model program yazmadı.</p>';
const repaired = (m) => (m.repaired?.length ? `<p class="tag good">Bölünen sayı onarıldı: ${esc(m.repaired.join(", "))}</p>` : "")
  + (m.renamed?.length ? `<p class="tag good">Python'a ayrılmış ad değiştirildi: ${esc(m.renamed.join(", "))}</p>` : "");
function verdict(o, recorded) {
  const ok = o.label === "guvenilir";
  $("verdict").className = "verdict" + (ok ? "" : " doubt"); $("verdict").hidden = false;
  $("verdict").innerHTML = `<div class="answer"><small>Cevap</small>${answer(o.answer)}</div><div><span class="stamp">${ok ? TICK + "Güvenilir" : QUERY + "Şüpheli"}</span><p>${esc(o.reason)}</p><p class="small">${recorded ? "Kayıtlı çözüm, canlı değil. " : ""}Toplam ${seconds(o.seconds)}</p></div>`;
}
function note(text) { $("notice").textContent = text; $("notice").hidden = false; }
$("ask").addEventListener("submit", async (e) => {
  e.preventDefault(); await booted;
  if (running) return running.abort();
  const text = $("question").value.trim();
  if (!text) return $("question").focus();
  const saved = examples.find((x) => x.text === text);
  if (status.live) run(text);
  else if (saved?.events) run(text, saved);
  else note("Canlı çözüm için model gerekiyor (python -m llmath.get_model). Şimdilik hazır örneklerden birini seçebilirsin.");
});
$("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("ask").requestSubmit(); });

/* --- Virgül tuzağı ------------------------------------------------------ */
let traps = [], results = null;
function trapHTML(m, gold) {
  const value = (x) => { const [a, b = 1] = String(x).split("/"); return a / b; };
  const right = m.ok ?? Math.abs(value(m.answer) - value(gold)) < 1e-6;
  return code(m.code, m.split) + `<p class="out">Çıktı: <b>${esc(m.answer ?? "yok")}${m.answer && plain(m.answer) !== m.answer ? ` = ${esc(plain(m.answer))}` : ""}</b><span class="tag ${right ? "good" : "bad"}">${right ? "Doğru" : `Yanlış, doğrusu ${esc(plain(gold))}`}</span></p>` + repaired(m) + (m.split?.length ? `<p>Program ${esc(m.split[0].split(" → ")[0])} yerine <b>${esc(m.split[0].split(" → ")[1])}</b> okudu.</p>` : "");
}
function showTrap() {
  const t = traps[$("trap-q").value]; if (!t) return;
  $("trap-text").textContent = t.text; $("trap-off").innerHTML = trapHTML(t.off, t.gold); $("trap-on").innerHTML = trapHTML(t.on, t.gold);
}
$("trap-q").addEventListener("change", showTrap);
$("trap-run").addEventListener("click", async () => {
  const t = traps[$("trap-q").value]; if (!t || running) return;
  busy(true); $("trap-off").innerHTML = $("trap-on").innerHTML = "";
  try {
    for (const [id, guard] of [["trap-off", false], ["trap-on", true]]) {
      const p = painter($(id), (x) => `<pre>${esc(x.replace(/^```(?:python|py)?\s*|```\s*$/g, ""))}</pre>`);
      await stream("app/program", { text: t.text, guard }, (e) => { if (e.type === "token") p.add(e.text); if (e.type === "error") throw new Error(e.message); if (e.type === "result") p.end(trapHTML({ ...e.outcome, code: e.outcome.code, ok: undefined }, t.gold)); });
    }
  } catch (err) { $("trap-on").innerHTML = `<p class="tag bad">${esc(err.message)}</p>`; } finally { running = null; busy(false); }
});

/* --- Sonuçlar ----------------------------------------------------------- */
const bar = (name, s, kind = "") => `<div class="bar ${kind}" title="${esc(name)}: ${s.k}/${s.n}, %95 güven aralığı %${num(s.low)}–${num(s.high)}"><span>${esc(name)}</span><div class="rail"><div class="fill" style="width:${(100 * s.k) / (s.n || 1)}%"></div></div><em>${pct(s)}<small>${s.k}/${s.n} soru</small></em></div>`;
function trapNumbers(n) {
  if (!n?.before) return "";
  return `<h2 style="margin-top:34px">85 Türkçe soruda ölçtük</h2><div class="bars" style="background:#fff">${bar("Koruma kapalı, doğru program", n.before.correct)}${n.after ? bar("Koruma açık, doğru program", n.after.correct, "main") : ""}${bar("Koruma kapalı, bölünen sayı", n.before.split, "warn")}${n.after ? bar("Koruma açık, bölünen sayı", n.after.split, "warn") : ""}</div>`;
}
function gap(method) {
  const rows = results.accuracy.filter((a) => a.method === method);
  return rows.map((a) => {
    const tr = (100 * a.tr.k) / a.tr.n, en = (100 * a.en.k) / a.en.n, d = tr - en;
    return `<div class="dumb" title="Türkçe ${a.tr.k}/${a.tr.n}, İngilizce ${a.en.k}/${a.en.n}, McNemar p = ${num(a.p, 3)}"><span>${esc(a.name)}</span><div class="rail"><i style="left:${Math.min(tr, en)}%;width:${Math.abs(d)}%"></i><u style="left:${en}%"></u><u class="tr" style="left:${tr}%"></u></div><b>${d > 0 ? "+" : d < 0 ? "−" : ""}${num(Math.abs(d))}<small class="small">${a.p < 0.05 ? "" : " (anlamsız)"}</small></b></div>`;
  }).join("") + '<div class="axis"><span></span><div><span>%0</span><span>%50</span><span>%100</span></div><span>puan</span></div>';
}
function heat() {
  const e = results.errors, last = ["belirlenemedi", "etiketsiz"], rest = { belirlenemedi: "Belirlenemedi", etiketsiz: "Henüz etiketlenmedi" }, codes = [...Object.keys(e.types), ...last].filter((c) => e.models.some((m) => m.types[c]));
  const total = (c) => e.models.reduce((s, m) => s + (m.types[c] || 0), 0); codes.sort((a, b) => last.indexOf(a) - last.indexOf(b) || total(b) - total(a));
  return `<div class="scroll"><table class="heat"><thead><tr><th>Hata türü</th>${e.models.map((m) => `<th>${esc(m.name)}<br><span class="small">${m.wrong} yanlış</span></th>`).join("")}</tr></thead><tbody>${codes.map((c) => {
    const t = e.types[c];
    return `<tr title="${esc(t ? `${t.definition} Örnek: ${t.example}` : c === "etiketsiz" ? "Bu yanlış cevapların hatası henüz belirlenmedi." : "Çıktı yarıda kesildi ya da görünür bir hata yok.")}"><td>${esc(t ? t.name : rest[c])}</td>${e.models.map((m) => { const k = m.types[c] || 0, s = k / (m.wrong || 1); return `<td class="v" style="background:rgb(36 71 201/${(Math.min(1, s * 1.6) * 0.85).toFixed(2)});color:${s > 0.3 ? "#fff" : "inherit"}">${k || ""}</td>`; }).join("")}</tr>`;
  }).join("")}</tbody></table></div>`;
}
function showResults() {
  const s = results.system;
  $("results-title").textContent = s ? `LLMath “güvenilir” dediğinde ${pct(s.all.trusted)} doğru` : "Küçük modeller Türkçede geride kalıyor";
  $("results-lead").textContent = `Altı model yapılandırması ${results.questions} soruya toplam ${results.answers.toLocaleString("tr-TR")} cevap verdi. Aşağıdaki her sayı bu kayıtlardan hesaplandı.`;
  const best = s && `<section><h2>LLMath tek başına modelden daha doğru</h2><p>Aynı model (Qwen3 8B) ${s.all.cot.n} Türkçe soruyu bir kez tek yöntemle, bir kez LLMath'in bütün akışıyla çözdü. LLMath ${s.all.better} yanlışı düzeltti, ${s.all.worse} doğruyu bozdu.</p><div class="bars">${bar("Tek yöntem", s.all.cot)}${bar("LLMath", s.all.system, "main")}</div><h2 style="margin-top:34px">Etiket neye yarıyor?</h2><p>Etiket konurken cevap anahtarı kullanılmaz. Anahtarla sonradan karşılaştırınca iki grup arasındaki fark görülüyor.</p><div class="bars">${bar("Güvenilir dediği", s.all.trusted, "main")}${bar("Şüpheli dediği", s.all.doubtful, "warn")}</div></section>`;
  $("results").innerHTML = (best || "") + (results.own ? gain(results.own) : "") + `<section><h2>Küçük modeller aynı soruyu Türkçe sorulunca daha çok yanılıyor</h2><p>Her nokta, iki dilde de sorulan aynı soruların doğru çözülme oranı.</p><div class="seg" role="group" aria-label="Yöntem"><button data-m="cot" aria-pressed="true">Adım adım</button><button data-m="pot" aria-pressed="false">Program</button></div><div class="key"><span>İngilizce</span><span class="tr">Türkçe</span></div><div id="gap">${gap("cot")}</div></section>
<section><h2>Modeller farklı yerlerde yanılıyor</h2><p>Yanlış cevapların ilk hatasına göre dağılımı. Etiketleri başka bir yapay zekâ modeli verdi, bu yüzden kesin değil, yaklaşık bir tablodur. Satırın üzerine gelince tanım görünür.</p>${heat()}</section>${results.own ? own(results.own) : ""}`;
  $("results").querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => { $("results").querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", x === b)); $("gap").innerHTML = gap(b.dataset.m); }));
}
const gain = (o) => `<section><h2>En büyük kazanç en küçük modelde</h2><p>Eğitilmemiş üç boy, aynı 300 Türkçe soru. Aynı model tek yöntemle ve LLMath'in bütün akışıyla.</p>${o.sizes.map((z) => `<h3>${esc(z.name)}</h3><div class="bars">${bar("Tek yöntem", z.one)}${bar("LLMath", z.system, "main")}</div>`).join("")}</section>`;
const own = (o) => `<section><h2>Modeli eğitmek ne kazandırdı?</h2><p>1.7B ve 4B boylarını, cevap anahtarıyla doğrulanmış Türkçe çözümlerle eğittik. 4B'yi bir kez de zor MATH soruları ekleyerek eğittik. Ölçümdeki sorular eğitimde kullanılmadı. Ondalık sayıyı virgülden bölme hatası sıfıra indi, bütün akışın doğruluğu ise belirgin biçimde değişmedi. Bu yüzden 8B boyunu eğitmedik.</p><div class="scroll"><table class="trained"><thead><tr><th rowspan="2">Doğru sayısı</th><th colspan="2">1.7B</th><th colspan="3">4B</th></tr><tr><th>Önce</th><th>Sonra</th><th>Önce</th><th>Sonra</th><th>Zor sorularla</th></tr></thead><tbody>${o.rows.map((r) => `<tr><td>${esc(r.name)}${r.less ? '<br><span class="small">az olması iyi</span>' : ""}</td>${r.cells.map((x) => `<td class="v" title="${x.k}/${x.n}${x.p == null ? "" : `, eğitimden öncesine göre McNemar p = ${x.p < 0.001 ? "0,001'den küçük" : num(x.p, 3)}`}">${x.p != null && x.p < 0.05 ? `<b>${x.k} *</b>` : x.k}</td>`).join("")}</tr>`).join("")}</tbody></table></div><p class="small">* Eğitimden öncesine göre istatistiksel olarak anlamlı fark (McNemar, p &lt; 0,05). Her satırda modeller aynı soruları çözdü.</p></section>`;

/* --- Karşılaştır -------------------------------------------------------- */
let cmp = null;
function fillQuestions() {
  $("cmp-q").innerHTML = cmp.questions.map((q, i) => [q, i]).filter(([q]) => q.set === $("cmp-set").value).map(([q, i]) => `<option value="${i}">${esc((q.text.tr || q.text.en).replace(/\s+/g, " ").slice(0, 90))}…</option>`).join("");
  showCompare();
}
function showCompare() {
  const q = cmp.questions[$("cmp-q").value]; if (!q) return;
  const langs = Object.keys(q.text).sort().reverse(), cols = langs.flatMap((l) => [["cot", l], ["pot", l]]), L = { tr: "Türkçe", en: "İngilizce" }, M = { cot: "adım adım", pot: "program" };
  const cell = (m, s, l) => { const c = q.cells[`${m}|${s}|${l}`]; return c ? `<button class="cell ${c.ok ? "good" : "bad"}" data-k="${m}|${s}|${l}" title="${esc(c.a ?? "cevap yok")}">${c.ok ? "✓" : "✗"} ${esc(c.a ?? "yok")}</button>` : '<button class="cell" disabled>—</button>'; };
  $("cmp").innerHTML = `<div class="big">${langs.map((l) => `<p>${rich(q.text[l])}</p>`).join("")}<p class="small">Doğru cevap: <b>${answer(q.gold)}</b></p></div><div class="scroll" style="margin-top:18px"><table><thead><tr><th>Model</th>${cols.map(([s, l]) => `<th class="c">${L[l]}<br><span class="small">${M[s]}</span></th>`).join("")}</tr></thead><tbody>${Object.entries(cmp.models).map(([m, name]) => `<tr><td>${esc(name)}</td>${cols.map(([s, l]) => `<td class="c">${cell(m, s, l)}</td>`).join("")}</tr>`).join("")}</tbody></table></div><div id="cmp-open"></div>`;
  $("cmp").querySelectorAll(".cell[data-k]").forEach((b) => b.addEventListener("click", () => {
    $("cmp").querySelectorAll(".cell").forEach((x) => x.setAttribute("aria-pressed", x === b));
    const [m, s, l] = b.dataset.k.split("|"), c = q.cells[b.dataset.k];
    $("cmp-open").innerHTML = `<h2>${esc(cmp.models[m])}, ${L[l]}, ${M[s]} <span class="tag ${c.ok ? "good" : "bad"}">${c.ok ? "Doğru" : "Yanlış"}</span></h2>` + (s === "pot" ? code(c.t) + `<p class="out">Çıktı: <b>${esc(c.o ?? "yok")}</b></p>${c.e ? `<p class="small">${esc(c.e.trim().split("\n").pop())}</p>` : ""}` : `<div class="solution">${solution(c.t) || "<p>Model cevap yazmadan çıktı sınırına ulaştı.</p>"}</div>`) + (c.cut ? '<p class="tag bad">Çıktı sınırına takıldı</p>' : "");
    $("cmp-open").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }));
}
$("cmp-set").addEventListener("change", fillQuestions); $("cmp-q").addEventListener("change", showCompare);

/* --- Alıştır ------------------------------------------------------------ */
let item = null; const score = { right: 0, all: 0 };
async function newQuestion() {
  try { item = { ...(await getJSON("app/practice?topic=" + encodeURIComponent($("topic").value))), open: true }; } catch { $("practice-text").textContent = "Soru üretilemedi. Uygulamanın çalıştığından emin ol."; return; }
  $("practice-text").textContent = item.text; $("practice-out").innerHTML = ""; $("practice-a").value = "";
}
$("practice-form").addEventListener("submit", async (e) => {
  e.preventDefault(); const value = $("practice-a").value.trim(); if (!item || !value) return;
  const r = await (await fetch("app/practice", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: item.id, answer: value }) })).json();
  const ok = r.status === "correct";
  if (item.open) { score.all++; score.right += ok; item.open = false; }
  $("practice-out").innerHTML = ok ? `<span class="stamp">${TICK}Aferin!</span>` : `<div class="doubt"><span class="stamp">${r.status === "unparsed" ? "Okuyamadım" : "Bir daha bak"}</span></div><details><summary>Doğru cevabı göster</summary><p class="answer" style="font-size:28px">${answer(r.gold)}</p></details>`;
  $("score").textContent = `İlk denemede ${score.all} sorunun ${score.right} tanesi doğru.`;
});
$("new-q").addEventListener("click", newQuestion); $("topic").addEventListener("change", newQuestion);
$("practice-solve").addEventListener("click", () => { if (!item) return; $("question").value = item.text; location.hash = "coz"; if (status.live && !running) run(item.text); });

/* --- Çözümümü denetle --------------------------------------------------- */
const SAMPLES = [
  ["3 eksiğinin 4 katı 20 olan sayı kaçtır?", "4(x - 3) = 20\n4x - 3 = 20\n4x = 23\nx = 23/4"],
  ["Kilosu 32,5 TL olan elmadan 3 kg alan biri 200 TL veriyor. Kaç TL para üstü alır?", "3 × 32,5 = 97,5\n200 - 97,5 = 112,5\nCevap: 112,5"],
  ["x² - 5x + 6 = 0 denkleminin kökleri toplamı kaçtır?", "x² - 5x + 6 = 0\n(x - 2)(x - 3) = 0\nx = 2 veya x = 3\n2 + 3 = 5"],
];
let sample = 0;
const attempt = async (text, reference) => {
  const r = await fetch("app/attempt", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, reference }) });
  if (!r.ok) throw new Error("Çözüm okunamadı."); return r.json();
};
function attemptHTML(r) {
  const head = r.first ? `<div class="doubt"><span class="stamp">${QUERY}İlk hata ${r.first}. satırda</span></div>` : r.checked ? `<span class="stamp">${TICK}Hesaplar doğru</span>` : `<p>Bu satırlarda yeniden yapabileceğim bir hesap ya da tek bilinmeyenli denklem bulamadım.</p>`;
  return head + `<ol class="lines">${r.lines.map((l) => `<li class="${l.number === r.first ? "wrong" : ""}">${esc(l.text)}${l.ok ? (l.kind ? '<span class="mark">✓</span>' : "") : l.number === r.first ? `<span class="mark bad">${esc(l.notes[0])}</span>` : ""}</li>`).join("")}</ol>` + (r.first ? '<p class="small">Sonraki satırlar bu hatanın devamı olabilir, önce bunu düzelt.</p>' : "") + '<div id="att-model"></div>';
}
$("att-sample").addEventListener("click", () => { [$("att-q").value, $("att-a").value] = SAMPLES[sample++ % SAMPLES.length]; $("att-form").requestSubmit(); });
$("att-form").addEventListener("submit", async (e) => {
  e.preventDefault(); if (running) return running.abort();
  const text = $("att-a").value.trim(), question = $("att-q").value.trim(); if (!text) return $("att-a").focus();
  try {
    const r = await attempt(text); $("att-out").innerHTML = attemptHTML(r);
    await booted; if (!question || !status.live) return;
    $("att-go").textContent = "Durdur"; $("att-model").innerHTML = '<p class="cursor">LLMath soruyu kendisi çözüyor</p>';
    let outcome = null;
    await stream("app/solve", { text: question, model: $("model").value || null }, (ev) => { if (ev.type === "error") throw new Error(ev.message); if (ev.type === "result") outcome = ev.outcome; });
    const same = (await attempt(text, outcome.answer || "-")).agrees, sure = outcome.label === "guvenilir";
    $("att-model").innerHTML = `<p>LLMath'in cevabı: <b>${answer(outcome.answer)}</b> <span class="tag ${sure ? "good" : "bad"}">${sure ? "Güvenilir" : "Şüpheli"}</span></p><p>${same ? "Senin cevabınla aynı." : !sure ? "Seninkinden farklı, ama LLMath de bu cevaptan emin değil." : r.first ? "Seninkinden farklı. İşaretli satırdan devam et." : "Seninkinden farklı. Yazdığın hesaplar tutuyor; soruyu denkleme ya da işleme çevirdiğin yere bak."}</p>`;
  } catch (err) { const box = $("att-model") || $("att-out"); box.innerHTML = `<p class="small">${err.name === "AbortError" ? "LLMath'in çözümü durduruldu." : esc(err.message)}</p>`; } finally { running = null; $("att-go").textContent = "Denetle"; }
});

/* --- Etiketleme: hakemi sınamak için insan etiketleri ------------------- */
const lab = { run: null, item: null, step: null, skip: [], target: 40 };
async function nextLabel() {
  const r = await getJSON(`runs/${lab.run}/annotation/next?annotator=human&finished=true&subset=P1,P3&skip=${lab.skip.join(",")}`);
  lab.item = r.item; lab.step = null; $("lab-form").reset();
  $("lab-count").textContent = r.done >= lab.target ? `${r.done} etiket tamam, hedefe ulaştın. İstersen devam edebilirsin.` : `${r.done} / ${lab.target} etiketlendi`;
  if (!r.item) { $("lab-q").textContent = "Etiketlenecek cevap kalmadı."; $("lab-steps").innerHTML = ""; return; }
  const i = r.item, isCode = Boolean(i.code), parts = isCode ? i.code.split("\n") : steps(i.solution);
  $("lab-q").innerHTML = rich(i.question);
  $("lab-title").textContent = isCode ? "Modelin programı" : "Modelin çözümü";
  $("lab-gold").innerHTML = `Doğru cevap <b>${answer(i.gold)}</b>, modelin cevabı <b>${answer(i.answer)}</b>`;
  $("lab-steps").innerHTML = parts.map((p, k) => (isCode && !p.trim() ? "" : `<button type="button" class="pick${isCode ? " mono" : ""}" data-s="${k + 1}" aria-pressed="false">${isCode ? esc(p) : rich(p)}</button>`)).join("") + (isCode ? `<p class="out">Çıktı: <b>${esc(i.exec_stdout?.trim() || "yok")}</b></p>${i.exec_error ? `<p class="small">${esc(i.exec_error.trim().split("\n").pop())}</p>` : ""}` : "");
  $("lab-steps").querySelectorAll(".pick").forEach((b) => b.addEventListener("click", () => { lab.step = +b.dataset.s; $("lab-steps").querySelectorAll(".pick").forEach((x) => x.setAttribute("aria-pressed", x === b)); }));
  window.scrollTo(0, 0);
}
$("lab-skip").addEventListener("click", () => { if (lab.item) { lab.skip.push(lab.item.response_id); nextLabel(); } });
$("lab-form").addEventListener("submit", async (e) => {
  e.preventDefault(); const type = new FormData(e.target).get("type"); if (!type || !lab.item) return;
  const r = await fetch("annotations", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ response_id: lab.item.response_id, annotator: "human", error_type: type, first_error_step: lab.step }) });
  if (r.ok) nextLabel(); else $("lab-count").textContent = "Kaydedilemedi, uygulamanın çalıştığını kontrol et.";
});

/* --- sayfalar ----------------------------------------------------------- */
const loaders = {
  tuzak: async () => { traps = await getJSON("data/traps.json"); $("trap-q").innerHTML = traps.map((t, i) => `<option value="${i}">${esc(t.text.slice(0, 95))}…</option>`).join(""); showTrap(); results ??= await getJSON("data/results.json"); $("trap-numbers").innerHTML = trapNumbers(results.numbers); },
  sonuclar: async () => { results ??= await getJSON("data/results.json"); showResults(); },
  karsilastir: async () => { cmp = await getJSON("data/answers.json"); $("cmp-set").innerHTML = Object.entries(cmp.sets).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join(""); fillQuestions(); },
  etiket: async () => {
    const [runs, t] = await Promise.all([getJSON("runs"), getJSON("taxonomy")]);
    lab.run = runs.find((r) => r.name === "main-2").id;
    $("lab-types").innerHTML = [...t.types.map((x) => [x.code, x.name, `${x.definition} <i>Örnek: ${esc(x.example)}</i>`]), ["belirlenemedi", "Belirlenemedi", "Görünür bir hata yok ya da türü belli değil."]].map(([c, n, d]) => `<label class="type"><input type="radio" name="type" value="${c}" required><span><b>${esc(n)}${c.length < 4 ? ` (${c})` : ""}</b><small>${d}</small></span></label>`).join("");
    await nextLabel();
  },
  alistir: async () => { $("topic").innerHTML = '<option value="">Karışık</option>' + status.topics.map((t) => `<option value="${esc(t)}">${esc(t[0].toLocaleUpperCase("tr") + t.slice(1))}</option>`).join(""); await newQuestion(); },
};
const ready = {};
async function show() {
  const name = document.querySelector(`[data-page="${location.hash.slice(1)}"]`) ? location.hash.slice(1) : "coz";
  document.querySelectorAll("[data-page]").forEach((p) => (p.hidden = p.dataset.page !== name));
  document.querySelectorAll("[data-head]").forEach((p) => (p.hidden = p.dataset.head !== name));
  document.querySelectorAll(".tabs a").forEach((a) => (a.hash === "#" + name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  window.scrollTo(0, 0);
  if (loaders[name] && !ready[name]) { ready[name] = true; try { await booted; await loaders[name](); } catch (err) { ready[name] = false; console.error(err); } }
}
const booted = (async () => {
  try { status = await getJSON("app/status"); } catch { /* yalnız kayıtlı veriler */ }
  try { examples = await getJSON("data/examples.json"); } catch { /* örnek yok */ }
  $("model").innerHTML = status.models.filter((m) => m.available).map((m) => `<option value="${esc(m.key)}">${esc(m.label.replace(" (yerel)", ""))}</option>`).join("");
  $("model").hidden = !status.live; $("trap-run").disabled = !status.live;
  if (!status.live) note("Yerel model bulunamadı, uygulama kayıtlı çözümlerle açıldı. Örnek soruları seçip izleyebilirsin.");
  if (status.phone) {
    $("phone").hidden = false; const q = qrcode(0, "M"); q.addData(status.phone); q.make();
    $("qr-code").innerHTML = q.createSvgTag({ cellSize: 8, margin: 16, scalable: true }); $("qr-url").textContent = status.phone;
  }
  $("examples").innerHTML = examples.map((x, i) => `<button type="button" data-i="${i}">${esc(x.name)}</button>`).join("");
  $("examples").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { const x = examples[b.dataset.i]; $("question").value = x.text; if (!status.live && !running) run(x.text, x); else $("question").focus(); }));
})();
booted.then(() => {   // boş sayfa yerine bitmiş bir örnek
  const x = examples.find((e) => e.events);
  if (!x || running || $("question").value) return;
  $("question").value = x.text; run(x.text, x, true); $("empty").hidden = false; if (!status.live) $("notice").hidden = false;
});
$("phone").addEventListener("click", () => $("qr").showModal()); $("qr-close").addEventListener("click", () => $("qr").close());
addEventListener("hashchange", show); show();
}
