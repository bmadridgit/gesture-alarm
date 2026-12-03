import { GestureRecognizer, FilesetResolver } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

/* ---------- config ---------- */
const HOLD_MS = 1000, MIN_SCORE = 0.7;
const GRID = ["Thumb_Up","Open_Palm","Victory","Pointing_Up","Thumb_Down","Okay"];  // the six selectable gestures

/* ---------- hand outlines (200x250 viewBox) ----------
   s = silhouette shapes (only the outer edge is drawn), l = inner detail lines (finger gaps, joints) */
const cap = (x1,y1,x2,y2,w=17) => {
  const dx=x2-x1, dy=y2-y1, L=Math.hypot(dx,dy), a=Math.atan2(dy,dx)*180/Math.PI;
  return `<rect x="${-L/2-w/2}" y="${-w/2}" width="${L+w}" height="${w}" rx="${w/2}" transform="translate(${(x1+x2)/2} ${(y1+y2)/2}) rotate(${a})"/>`;
};
const raw = (s, l='') => ({ s, l });
// extended finger: capsule plus two joint creases
const fin = (x1,y1,x2,y2,w=17) => {
  const dx=x2-x1, dy=y2-y1, L=Math.hypot(dx,dy), nx=-dy/L, ny=dx/L, h=w*.28;
  const ticks = [.42,.7].map(f => { const px=x1+dx*f, py=y1+dy*f;
    return `M${(px-nx*h).toFixed(1)} ${(py-ny*h).toFixed(1)}L${(px+nx*h).toFixed(1)} ${(py+ny*h).toFixed(1)}`; }).join('');
  return { s: cap(x1,y1,x2,y2,w), l: ticks };
};
const mk = (...p) => ({ s: p.map(x=>x.s).join(''), l: p.map(x=>x.l||'').join('') });

const OPEN_PALM = raw('<rect x="57" y="118" width="86" height="76" rx="30"/>');
// fist seen from the front: four curled finger pads, thumb folded across
const FIST_BODY = raw('<rect x="55" y="106" width="90" height="86" rx="34"/>');
const pad = x => raw(cap(x,114,x,148,20));
const thumbAcross = (y1,y2,x2=120) => raw(cap(72,y1,x2,y2,19),
  `M70.4 ${y1-9.4}L${x2-1.6} ${y2-9.4}`);
// fist seen from the side (thumbs up/down): stacked curled fingers
const SIDE_BODY = raw('<rect x="60" y="120" width="70" height="80" rx="28"/>',
  'M84 140.5H128M84 157.5H128M84 174.5H128');
const bands = [132,149,166,183].map(y => raw(cap(82,y,128,y)));

const GESTURES = {
  Open_Palm: { label:"Open palm", art: mk(OPEN_PALM,
    fin(70,130,64,60), fin(89,128,88,50), fin(108,130,112,58), fin(127,134,136,76),
    fin(60,170,38,146,18), fin(38,146,28,120,16)) },
  Closed_Fist: { label:"Fist", art: mk(FIST_BODY, pad(68), pad(89), pad(110), pad(131),
    raw('', 'M78.5 120V156M99.5 120V156M120.5 120V156'), thumbAcross(166,158)) },
  Thumb_Up: { label:"Thumbs up", art: mk(SIDE_BODY, ...bands,
    fin(76,126,74,88,19), fin(74,88,74,58,17)) },
  Thumb_Down: { label:"Thumbs down", flip:true, art: mk(SIDE_BODY, ...bands,
    fin(76,126,74,88,19), fin(74,88,74,58,17)) },
  Pointing_Up: { label:"Point up", art: mk(FIST_BODY, pad(89), pad(110), pad(131),
    fin(68,124,66,52,18), raw('', 'M78.5 130V156M99.5 120V156M120.5 120V156'),
    thumbAcross(166,158)) },
  Victory: { label:"Peace sign", art: mk(FIST_BODY, pad(110), pad(131),
    fin(70,126,56,54), fin(92,126,104,46), raw('', 'M120.5 120V150'),
    thumbAcross(168,160,124)) },
  Okay: { label:"Okay", art: mk(OPEN_PALM, raw('<circle cx="80" cy="108" r="19"/>'),
    fin(64,168,66,132,19), fin(104,128,108,52), fin(121,130,128,60), fin(136,138,148,86),
    raw('', 'M71 108a9 9 0 1 0 18 0a9 9 0 1 0-18 0')) }
};

let uid = 0;
function handSVG(g) {
  const id = "m" + (uid++);
  const wrap = x => g.flip ? `<g transform="translate(0 250) scale(1 -1)">${x}</g>` : x;
  // mask hides the stroke halves inside the hand, so only the outer silhouette shows
  return `<svg viewBox="0 0 200 250" aria-hidden="true">
    <mask id="${id}"><rect width="200" height="250" fill="#fff"/><g fill="#000">${wrap(g.art.s)}</g></mask>
    <g class="fill">${wrap(g.art.s)}</g>
    <g class="outline" mask="url(#${id})">${wrap(g.art.s)}</g>
    ${wrap(`<path class="detail" d="${g.art.l}"/>`)}</svg>`;
}

/* ---------- okay detection (not a MediaPipe preset) ---------- */
const d = (a,b) => Math.hypot(a.x-b.x, a.y-b.y);
function isOkay(lm) {
  const palm = d(lm[0], lm[9]);
  const loop = d(lm[4], lm[8]) < 0.35 * palm;
  const up = [[12,10],[16,14],[20,18]].every(([t,p]) => d(lm[t],lm[0]) > d(lm[p],lm[0]));
  return loop && up;
}
// is the hand roughly inside the on-screen outline? (landmarks are 0–1 of the video frame)
function inOutline(lm) {
  const xs = lm.map(p=>p.x), ys = lm.map(p=>p.y);
  const w = Math.max(...xs)-Math.min(...xs), h = Math.max(...ys)-Math.min(...ys);
  const cx = (Math.max(...xs)+Math.min(...xs))/2, cy = (Math.max(...ys)+Math.min(...ys))/2;
  return cx>.3 && cx<.7 && cy>.3 && cy<.75 && w>.15 && w<.6 && h>.2 && h<.75;
}

/* ---------- model ---------- */
let recognizer;
async function loadModel() {
  const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  recognizer = await GestureRecognizer.createFromOptions(fs, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task" },
    runningMode: "VIDEO", numHands: 1
  });
}

/* ---------- sound: soft marimba-style chime that fades in ---------- */
let ctx, master, loopTimer;
const MOTIF = [659.25, 783.99, 987.77, 783.99, 659.25, 783.99, 987.77, 1318.51]; // E5 G5 B5 ...
const NOTE_GAP = 0.16, REPEAT_MS = 2600, FADE_IN_S = 25;   // tweak these to taste

function note(freq, t, dur = 0.55) {
  const g = ctx.createGain(), o1 = ctx.createOscillator(), o2 = ctx.createOscillator(), g2 = ctx.createGain();
  o1.type = o2.type = "sine";
  o1.frequency.value = freq; o2.frequency.value = freq * 4;   // quiet overtone gives the wooden "tock"
  g2.gain.value = 0.12;
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(0.5, t + 0.006);
  g.gain.exponentialRampToValueAtTime(0.001, t + dur);
  o1.connect(g); o2.connect(g2).connect(g); g.connect(master);
  o1.start(t); o2.start(t); o1.stop(t + dur); o2.stop(t + dur);
}
function startSound() {
  master = ctx.createGain();
  master.gain.setValueAtTime(0.15, ctx.currentTime);
  master.gain.linearRampToValueAtTime(1, ctx.currentTime + FADE_IN_S);  // starts gentle, gets louder
  master.connect(ctx.destination);
  const play = () => { const t = ctx.currentTime + 0.05; MOTIF.forEach((f,i) => note(f, t + i * NOTE_GAP)); };
  play(); loopTimer = setInterval(play, REPEAT_MS);
}
function stopSound() {
  clearInterval(loopTimer);
  if (master) { master.gain.cancelScheduledValues(ctx.currentTime); master.gain.setTargetAtTime(0, ctx.currentTime, 0.05); }
}

/* ---------- UI helpers ---------- */
const $ = id => document.getElementById(id);
const show = id => document.querySelectorAll(".screen").forEach(s => s.classList.toggle("active", s.id === id));
function setStatus(text, go=false) {
  $("status").classList.toggle("go", go);
  $("status").querySelector("span").textContent = text;
}
function setProgress(step) {
  [...$("segs").children].forEach((s,i) => {
    s.classList.toggle("on", i <= step);
    s.classList.toggle("cur", i === step);
  });
}
function showTarget(key) {
  $("hand").innerHTML = handSVG(GESTURES[key]);
  $("name").textContent = GESTURES[key].label;
  $("card").classList.remove("hit");
  $("ringc").style.strokeDashoffset = 100;
}

/* ---------- alarm flow ---------- */
let mode = "ring", testKey, alarm = null, snoozing = false, handling = false, trialCond = "Normal";
let stream, raf, seq, step, holdStart, cooldownUntil, ringStart, lastFirst = null;
let handStart, handLostAt, wrongStart, epFail, failed = 0;
const trials = [];
const fmt = t => { const [h, m] = t.split(":").map(Number); return `${h % 12 || 12}:${String(m).padStart(2, "0")}<small>${h < 12 ? "AM" : "PM"}</small>`; };
const clearAttempt = () => { handStart = handLostAt = wrongStart = null; epFail = false; };

function pickSequence() {
  const pool = (alarm?.gestures.length ? alarm.gestures : GRID).slice();
  for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(Math.random()*(i+1)); [pool[i],pool[j]] = [pool[j],pool[i]]; }
  if (pool.length > 1 && pool[0] === lastFirst) pool.push(pool.shift());   // gesture changes between trials
  return pool.slice(0, snoozing ? 1 : (alarm?.n ?? 1));
}
async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } });
  $("video").srcObject = stream; await $("video").play();
}
function stopCamera() { cancelAnimationFrame(raf); stream?.getTracks().forEach(t => t.stop()); stream = null; }

async function ring() {
  mode = "ring"; trialCond = $("cond").value; handling = trialCond === "Handling check";
  seq = pickSequence(); step = 0; lastFirst = seq[0]; failed = 0; clearAttempt();
  holdStart = null; cooldownUntil = 0;
  document.body.classList.remove("testing");
  document.querySelectorAll("#s-ring .time,#s-done .time").forEach(e => e.innerHTML = fmt(alarm?.time || "07:00"));
  [...$("segs").children].forEach((b,i) => b.style.display = i < seq.length ? "" : "none");
  $("loading").textContent = ""; $("fend").hidden = !handling;
  show("s-ring"); setProgress(0); showTarget(seq[0]); setStatus("Looking for hand…");
  startSound(); ringStart = performance.now();
  try { await startCamera(); loop(); }
  catch (e) { console.error(e); setStatus("Camera error: " + (e.name || e.message)); }
}

async function openTest(key) {
  mode = "test"; testKey = key; clearAttempt(); holdStart = null; cooldownUntil = 0;
  document.body.classList.add("testing");
  $("ttitle").textContent = "Test: " + GESTURES[key].label;
  show("s-ring"); showTarget(key); setStatus("Not detected");
  try { await startCamera(); loop(); }
  catch (e) { console.error(e); setStatus("Camera error: " + (e.name || e.message)); }
}

function loop() {
  const v = $("video"), now = performance.now();
  if (v.readyState >= 2 && now > cooldownUntil) {
    const res = recognizer.recognizeForVideo(v, now);
    const lm = res.landmarks[0], top = res.gestures[0]?.[0];
    const target = mode === "test" ? testKey : seq[step];
    const LOOK = mode === "test" ? "Not detected" : "Looking for hand…";
    let seen = null;
    if (lm) seen = isOkay(lm) ? "Okay" : (top?.score >= MIN_SCORE ? top.categoryName : null);
    const wrong = lm && seen && seen !== "None" && seen !== target;

    // failed attempt = hand shown, then withdrawn (or a wrong pose held ~1s) without "Recognized"
    if (lm) { if (!handStart) { handStart = now; epFail = false; } handLostAt = null; }
    else if (handStart) {
      handLostAt ??= now;
      if (now - handLostAt > 500) { if (!epFail && handLostAt - handStart > 500) failed++; clearAttempt(); }
    }
    if (wrong) { wrongStart ??= now; if (!epFail && now - wrongStart > 800) { failed++; epFail = true; } }
    else wrongStart = null;

    if (!lm) reset(LOOK);
    else if (!inOutline(lm)) reset("Move your hand into the outline");
    else if (seen === target) {
      holdStart ??= now;
      const pct = Math.min(100, (now - holdStart) / HOLD_MS * 100);
      $("card").classList.add("hit"); $("ringc").style.strokeDashoffset = 100 - pct;
      setStatus("Hold it…", true);
      if (pct >= 100) return advance();
    } else reset(wrong ? `That’s not it. Try ${GESTURES[target].label.toLowerCase()}` : LOOK);
  }
  raf = requestAnimationFrame(loop);
}

function reset(msg) {
  holdStart = null;
  $("card").classList.remove("hit");
  $("ringc").style.strokeDashoffset = 100;
  setStatus(msg);
}

function advance() {
  holdStart = null; clearAttempt();
  setStatus("Recognized", true);
  if (mode === "test") { cooldownUntil = performance.now() + 1500; raf = requestAnimationFrame(loop); return; }
  step++;
  if (step >= seq.length) { cancelAnimationFrame(raf); return setTimeout(dismiss, 700); }
  cooldownUntil = performance.now() + 900;
  setTimeout(() => { setProgress(step); showTarget(seq[step]); setStatus("Looking for hand…"); }, 700);
  raf = requestAnimationFrame(loop);
}

function finish(falseDismiss) {
  stopSound(); stopCamera();
  if (snoozing) return;
  trials.push({ n: trials.length + 1, pid: $("pid").value, ver: $("ver").value, cond: trialCond, gestures: seq.join("+"),
    ms: Math.round(performance.now() - ringStart), failed, first: failed === 0, falseDismiss });
  renderLog();
  if (SESSION && !IS_FAC) send({ t: "trial", trial: trials[trials.length - 1] });   // report to the facilitator laptop
}
function dismiss() {
  finish(handling);       // a handling-check trial that ends in a dismissal counts as a false dismissal
  if (snoozing) {         // snooze: rings again in 5 min (10 s for the demo)
    snoozing = false; show("s-start");
    $("loading").textContent = "Snoozed. Rings again in 10 seconds.";
    setTimeout(ring, 10000); return;
  }
  show("s-done");
}

/* ---------- alarm list + new alarm screens ---------- */
const DAYS = ["M","T","W","T","F","S","S"];
let sel = new Set(), n = 1;

function renderList() {
  $("empty").hidden = !!alarm;
  $("alarms").innerHTML = alarm ? `<li><div><div class="atime">${fmt(alarm.time)}</div>
    <div class="muted">Lecture Class · ${alarm.gestures.length} gestures · ${alarm.n} per alarm</div></div><span class="toggle"></span></li>` : "";
}
function syncSel() {
  document.querySelectorAll(".gcard").forEach(c => { const on = sel.has(c.dataset.k); c.classList.toggle("on", on); c.setAttribute("aria-pressed", on); });
  $("count").textContent = sel.size; $("save").disabled = sel.size < 3;
}
function buildEdit() {
  sel = new Set(); n = 1;
  $("days").innerHTML = DAYS.map((d,i) => `<button class="day ${i < 5 ? "on" : ""}">${d}</button>`).join("");
  $("grid").innerHTML = GRID.map(k => `<div class="gcard" data-k="${k}" tabindex="0" role="button" aria-pressed="false">
    <div class="gprev">${handSVG(GESTURES[k])}</div><div class="gname">${GESTURES[k].label}</div>
    <button class="test" data-test="${k}">Test</button></div>`).join("");
  [...$("diff").children].forEach(b => b.classList.toggle("on", b.dataset.n === "1"));
  syncSel(); show("s-edit");
}
function toggleCard(c) { const k = c.dataset.k; sel.has(k) ? sel.delete(k) : sel.add(k); syncSel(); }

/* ---------- remote control: laptop facilitator <-> participant phone, via ntfy.sh ---------- */
const params = new URLSearchParams(location.search);
const SESSION = (params.get("s") || "").replace(/[^a-z0-9]/gi, "");      // same code on both devices
const IS_FAC = params.get("f") === "1" && !!SESSION;                     // laptop uses &f=1
const TOPIC = SESSION ? "https://ntfy.sh/gesturealarm-" + SESSION : null;
const send = m => { if (TOPIC) fetch(TOPIC, { method: "POST", body: JSON.stringify(m) }).catch(console.error); };
function listen(onMsg) {
  if (!TOPIC) return;
  const es = new EventSource(TOPIC + "/sse");
  es.onmessage = e => { try { const d = JSON.parse(e.data); if (d.event === "message") onMsg(JSON.parse(d.message)); } catch {} };
}

/* ---------- facilitator panel ---------- */
function renderLog() {
  $("ftable").innerHTML = "<tr><th>#</th><th>Cond</th><th>Gesture</th><th>Sec</th><th>Fail</th><th>1st</th></tr>" +
    trials.map(t => `<tr><td>${t.n}</td><td>${t.cond}</td><td>${t.gestures}</td><td>${(t.ms/1000).toFixed(1)}</td><td>${t.failed}</td>
      <td>${t.falseDismiss ? "FALSE" : t.first ? "✓" : "✗"}</td></tr>`).join("");
}
const toggleFac = () => $("fac").hidden = !$("fac").hidden;

/* ---------- wiring ---------- */
$("start").onclick = async () => {
  ctx = new AudioContext(); await ctx.resume();        // audio must start from a click
  $("loading").textContent = "Loading hand model…";
  if (!recognizer) await loadModel();
  $("loading").textContent = "";
  renderList(); show("s-list");
  send({ t: "hello" });
};
$("plus").onclick = buildEdit;
$("cancel").onclick = () => show("s-list");
$("days").onclick = e => e.target.closest(".day")?.classList.toggle("on");
$("diff").onclick = e => {
  const b = e.target.closest("button"); if (!b) return;
  n = +b.dataset.n; [...$("diff").children].forEach(x => x.classList.toggle("on", x === b));
};
$("grid").onclick = e => {
  const t = e.target.closest("[data-test]"); if (t) return openTest(t.dataset.test);
  const c = e.target.closest(".gcard"); if (c) toggleCard(c);
};
$("grid").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); const c = e.target.closest(".gcard"); if (c && e.target === c) toggleCard(c); } };
$("save").onclick = () => {
  alarm = { time: $("time").value || "07:00", gestures: [...sel], n,
    days: [...document.querySelectorAll(".day")].map(d => d.classList.contains("on")) };
  renderList(); show("s-list");
};
$("tback").onclick = () => { stopCamera(); show("s-edit"); };
$("done").onclick = () => show("s-list");
$("snooze").onclick = () => { snoozing = true; ring(); };

$("ftoggle").onclick = toggleFac;
addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === "f") toggleFac();
  if (k === "r") ringSoon(5000 + Math.random() * 15000);   // hidden shortcut: random 5–20 s delay
});
let ringTimer;
function ringSoon(ms) {                      // hides the panel so the screen looks normal while waiting
  if (IS_FAC) return send({ t: "ring", ms, cond: $("cond").value, pid: $("pid").value, ver: $("ver").value });  // ring the phone
  if (!recognizer) return alert("Press Start alarm demo first.");
  $("fac").hidden = true; clearTimeout(ringTimer);
  ringTimer = setTimeout(ring, ms);
}
$("fring").onclick = () => ringSoon(0);
$("frand").onclick = () => ringSoon(5000 + Math.random() * 15000);
$("fend").onclick = () => { if (IS_FAC) return send({ t: "end" }); finish(false); $("fend").hidden = true; show("s-list"); };
$("fclear").onclick = () => { trials.length = 0; renderLog(); };
$("fcsv").onclick = () => {
  const rows = [["participant","version","trial","condition","gestures","time_s","failed_attempts","first_try","false_dismissal"],
    ...trials.map(t => [t.pid, t.ver, t.n, t.cond, t.gestures, (t.ms/1000).toFixed(2), t.failed, t.first, t.falseDismiss])];
  navigator.clipboard.writeText(rows.map(r => r.join(",")).join("\n"));
  $("fcsv").textContent = "Copied"; setTimeout(() => $("fcsv").textContent = "Copy CSV", 1200);
};

/* ---------- remote wiring ---------- */
if (IS_FAC) {
  document.body.classList.add("remote-fac");
  $("fac").hidden = false; $("fend").hidden = false;
  $("furls").textContent = "Phone URL: " + location.origin + location.pathname + "?s=" + SESSION;
  $("fstate").textContent = "Waiting for phone…";
}
listen(m => {
  if (IS_FAC) {
    if (m.t === "hello") $("fstate").textContent = "Phone connected ✓";
    if (m.t === "trial") { trials.push({ ...m.trial, n: trials.length + 1 }); renderLog(); }
  } else if (recognizer) {
    if (m.t === "ring") { $("cond").value = m.cond; $("pid").value = m.pid; $("ver").value = m.ver; clearTimeout(ringTimer); ringTimer = setTimeout(ring, m.ms); }
    if (m.t === "end" && handling) { finish(false); $("fend").hidden = true; show("s-list"); }
  }
});