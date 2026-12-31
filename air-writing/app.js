"use strict";
const $ = id => document.getElementById(id);

/* ---------- texts ---------- */
const T = {
 en: {
  title:"Air writing", sub:"Draw a digit in the air with your index finger. A small neural network reads it.",
  start:"Start camera", stop:"Stop camera", undo:"Undo", clear:"Clear", dark:"Dark theme", light:"Light theme",
  privacy:"Your video stays in this browser. It is not uploaded or recorded, and this page contacts no other site.",
  howTitle:"How to draw", how1:"Start the camera and show one hand, a little away from it.",
  how2:"Pinch (thumb and index together) to put the pen down. Move to draw. Open the fingers to lift it.",
  how3:"Digits with several strokes: pinch again while the bar on top is running. After that, a new pinch starts a new digit.",
  how4:"No camera? Draw on the panel with a mouse or a finger.",
  hintMouse:"Draw one digit here, or start the camera", hintShow:"Show me your hand", hintPinch:"Pinch to draw",
  drawing:"Drawing. Open your fingers to stop.",
  loading:"Loading the hand tracker (about 22 MB, only the first time)…", asking:"Waiting for camera permission…",
  eFile:"The camera needs a local server: run python3 serve.py and open http://localhost:8000. Drawing with the mouse works here.",
  eSecure:"The camera only works on localhost or over HTTPS. You can still draw with the mouse or a finger.",
  eDenied:"Camera permission was denied. Allow it in the address bar, or draw with the mouse or a finger.",
  eNone:"No camera found. Draw with the mouse or a finger.",
  eBusy:"The camera could not be opened (is another app using it?). Draw with the mouse or a finger.",
  eModel:"The hand tracker could not start in this browser. Draw with the mouse or a finger.",
  eEnded:"The camera stopped.",
  inkAlt:"Drawing area", sees:"What the network sees", empty:"Draw something and I will guess it.",
  sure:(d,p)=>`I read a ${d}. Confidence ${p}.`, unsure:(d,e)=>`Not sure: maybe a ${d}, maybe a ${e}.`,
  foot:(p,a)=>`Recognition: the ${p}-parameter network of the “Draw a digit” demo (test accuracy on MNIST ${a}; air drawings are harder). Hand tracking: MediaPipe Tasks, Apache 2.0.`,
 },
 es: {
  title:"Escribe en el aire", sub:"Dibuja un dígito en el aire con el índice. Una red neuronal pequeña lo lee.",
  start:"Encender cámara", stop:"Apagar cámara", undo:"Deshacer", clear:"Borrar", dark:"Tema oscuro", light:"Tema claro",
  privacy:"El vídeo no sale de este navegador. No se sube ni se graba, y esta página no contacta con ningún otro sitio.",
  howTitle:"Cómo se dibuja", how1:"Enciende la cámara y enseña una mano, un poco separada.",
  how2:"Haz una pinza (pulgar e índice juntos) para apoyar el lápiz. Muévete para dibujar. Abre los dedos para levantarlo.",
  how3:"Dígitos de varios trazos: vuelve a pinzar mientras corre la barra de arriba. Después, una pinza nueva empieza otro dígito.",
  how4:"¿Sin cámara? Dibuja en el panel con el ratón o el dedo.",
  hintMouse:"Dibuja aquí un dígito o enciende la cámara", hintShow:"Enséñame la mano", hintPinch:"Haz una pinza para dibujar",
  drawing:"Dibujando. Abre los dedos para parar.",
  loading:"Cargando el seguimiento de mano (unos 22 MB, solo la primera vez)…", asking:"Esperando el permiso de la cámara…",
  eFile:"La cámara necesita un servidor local: ejecuta python3 serve.py y abre http://localhost:8000. Aquí se puede dibujar con el ratón.",
  eSecure:"La cámara solo funciona en localhost o con HTTPS. Puedes dibujar con el ratón o el dedo.",
  eDenied:"Permiso de cámara denegado. Actívalo en la barra de direcciones o dibuja con el ratón o el dedo.",
  eNone:"No encuentro ninguna cámara. Dibuja con el ratón o el dedo.",
  eBusy:"No se ha podido abrir la cámara (¿la usa otra aplicación?). Dibuja con el ratón o el dedo.",
  eModel:"El seguimiento de mano no arranca en este navegador. Dibuja con el ratón o el dedo.",
  eEnded:"La cámara se ha parado.",
  inkAlt:"Zona de dibujo", sees:"Lo que ve la red", empty:"Dibuja algo y lo adivino.",
  sure:(d,p)=>`Leo un ${d}. Confianza: ${p}.`, unsure:(d,e)=>`No lo tengo claro: quizá un ${d}, quizá un ${e}.`,
  foot:(p,a)=>`Reconocimiento: la red de ${p} parámetros de la demo «Draw a digit» (acierto en test de MNIST: ${a}; en el aire es más difícil). Seguimiento de mano: MediaPipe Tasks, Apache 2.0.`,
 }
};
const store = {get:k => { try { return localStorage.getItem(k); } catch { return null; } }, set:(k,v) => { try { localStorage.setItem(k,v); } catch {} }};
let lang = store.get("air-lang") === "es" ? "es" : "en";
const t = (k, ...a) => typeof T[lang][k] === "function" ? T[lang][k](...a) : T[lang][k];
const pct = v => (v*100).toLocaleString(lang === "es" ? "es-ES" : "en-US", {minimumFractionDigits:1, maximumFractionDigits:1}) + (lang === "es" ? " %" : "%");

/* ---------- strokes ----------
   Points are in units of the stage height (x: 0..aspect, y: 0..1), so both axes
   have the same scale whatever the shape of the camera image. */
const stage = $("stage"), video = $("video"), ink = $("ink");
let aspect = 4/3, strokes = [], res = null, queued = false;
const NEW_DIGIT_MS = 3000;   /* camera mode: a pinch after this pause starts a new digit */
const MIN_STROKE = .03;      /* camera mode: shorter strokes are accidental pinches */
let lastLift = 0;

function changed(){
  if (!queued){ queued = true; requestAnimationFrame(() => { queued = false; compute(); drawInk(); }); }
}
function compute(){
  const x = Digit.preprocess(strokes);
  res = x && Digit.forward(x);
  drawVerdict(); drawSees(x); hint();
}
function penDown(p, now){
  if (lastLift && now - lastLift > NEW_DIGIT_MS) strokes = [];
  if (active !== null){   /* a pinch takes over from the mouse: its stroke ends here */
    try { ink.releasePointerCapture(active); } catch {}
    active = null;
  }
  lastLift = 0;
  strokes.push([p]); changed();
}
function addPoint(p){
  const s = strokes[strokes.length-1], q = s && s[s.length-1];
  if (q && Math.hypot(p[0]-q[0], p[1]-q[1]) > .004){ s.push(p); changed(); }
}
function penUp(now){
  const s = strokes[strokes.length-1];
  let length = 0;
  for (let i = 1; s && i < s.length; i++) length += Math.hypot(s[i][0]-s[i-1][0], s[i][1]-s[i-1][1]);
  if (length < MIN_STROKE) strokes.pop();
  lastLift = strokes.length ? now : 0;
  changed();
}

/* ---------- gesture: pinch with hysteresis, smoothing ---------- */
const PINCH = {on:.32, off:.5};  /* thumb-index distance / palm size */
const ON_FRAMES = 2, OFF_FRAMES = 3, LOST_MS = 250;

/* One Euro filter: smooth when slow, responsive when fast. */
function oneEuro(minCutoff = 1.2, beta = 4){
  let x = null, dx = 0, last = 0;
  const alpha = (cutoff, dt) => 1 / (1 + 1 / (2*Math.PI*cutoff*dt));
  return (v, now) => {
    if (x === null || now - last > LOST_MS){ x = v; dx = 0; last = now; return v; }
    const dt = Math.max(.001, (now - last)/1000); last = now;
    dx += alpha(1, dt) * ((v - x)/dt - dx);
    x += alpha(minCutoff + beta*Math.abs(dx), dt) * (v - x);
    return x;
  };
}

const pen = {down:false, on:0, off:0, held:[], seen:0, cursor:null, thumb:null, index:null, fx:oneEuro(), fy:oneEuro()};
function lift(now){
  if (pen.down){ pen.down = false; penUp(now); }
  pen.on = pen.off = 0; pen.held = [];
}
/* lm: 21 landmarks from MediaPipe in image coordinates (0..1), or null. */
function hand(lm, now){
  if (!lm){
    if (now - pen.seen > LOST_MS){ lift(now); pen.cursor = null; }
    return;
  }
  pen.seen = now;
  const at = i => [(1 - lm[i].x) * aspect, lm[i].y];   /* mirrored, like the preview */
  const dist = (a,b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
  const palm = Math.max(dist(at(0), at(9)), 1.2*dist(at(5), at(17)), 1e-6);
  pen.thumb = at(4); pen.index = at(8);
  const ratio = pen.ratio = dist(pen.thumb, pen.index) / palm;
  const p = [pen.fx(pen.index[0], now), pen.fy(pen.index[1], now)];
  pen.cursor = p;
  if (!pen.down){
    if (ratio < PINCH.on){
      pen.held.push(p);
      if (++pen.on >= ON_FRAMES){
        pen.down = true; penDown(pen.held[0], now); pen.held.slice(1).forEach(addPoint);
        pen.on = 0; pen.held = [];
      }
    } else { pen.on = 0; pen.held = []; }
  } else if (ratio > PINCH.off){
    /* Keep these points aside: the finger drifts while the pinch opens. */
    pen.held.push(p);
    if (++pen.off >= OFF_FRAMES) lift(now);
  } else {
    pen.held.forEach(addPoint); pen.held = []; pen.off = 0;
    addPoint(p);
  }
}

/* ---------- camera ---------- */
let landmarker = null, stream = null, session = 0, state = "off", message = "", frameTime = -1, frames = 0, detections = 0;

async function makeLandmarker(){
  const vision = await import("./vendor/mediapipe/vision_bundle.mjs");
  const base = new URL("vendor/mediapipe/", location.href).href;
  const files = await vision.FilesetResolver.forVisionTasks(base + "wasm");
  const options = delegate => ({baseOptions:{modelAssetPath:base + "hand_landmarker.task", delegate},
    runningMode:"VIDEO", numHands:1});
  try { return await vision.HandLandmarker.createFromOptions(files, options("GPU")); }
  catch { return await vision.HandLandmarker.createFromOptions(files, options("CPU")); }
}

function say(key){ message = key; $("status").textContent = key ? t(key) : ""; }

async function startCamera(){
  if (location.protocol === "file:") return say("eFile");
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) return say("eSecure");
  const mine = ++session;
  state = "starting"; labels(); say("asking");
  let media = null, step = "camera";
  try {
    media = await navigator.mediaDevices.getUserMedia({audio:false, video:{facingMode:"user", width:{ideal:640}, height:{ideal:480}}});
    if (mine !== session) return media.getTracks().forEach(tr => tr.stop());
    stream = media;
    step = "model"; say("loading");
    landmarker ||= await makeLandmarker();
    if (mine !== session) return;
    step = "camera";
    video.srcObject = media; video.hidden = false;
    await video.play();
    if (mine !== session) return;
  } catch (e) {
    if (mine !== session) return;
    console.warn(e);
    stopCamera();
    return say(step === "model" ? "eModel" : e.name === "NotAllowedError" || e.name === "SecurityError" ? "eDenied"
             : e.name === "NotFoundError" || e.name === "OverconstrainedError" ? "eNone" : "eBusy");
  }
  media.getVideoTracks()[0].onended = () => { if (mine === session){ stopCamera(); say("eEnded"); } };
  state = "on"; say(""); strokes = []; lastLift = 0; frameTime = -1;
  fit(); labels(); changed();
  requestAnimationFrame(() => loop(mine));
}

function stopCamera(){
  session++;
  stream?.getTracks().forEach(tr => tr.stop());
  stream = null; video.srcObject = null; video.hidden = true;
  const was = state; state = "off";
  lift(performance.now()); pen.cursor = null;
  if (was === "on"){ strokes = []; lastLift = 0; }
  say(""); fit(); labels(); changed();
}

function loop(mine){
  if (mine !== session) return;
  if (video.videoWidth && video.videoWidth/video.videoHeight !== aspect){ strokes = []; lift(performance.now()); fit(); }
  if (video.readyState >= 2 && video.currentTime !== frameTime){
    frameTime = video.currentTime;
    const now = performance.now();
    let found;
    try { found = landmarker.detectForVideo(video, now); }
    catch (e) { console.warn(e); landmarker = null; stopCamera(); return say("eModel"); }
    frames++;
    const lm = found.landmarks[0] || null;
    if (lm) detections++;
    hand(lm, now);
    hint(); drawInk();
  } else drawInk();
  requestAnimationFrame(() => loop(mine));
}

/* ---------- mouse and touch ---------- */
let active = null;
const at = e => { const r = ink.getBoundingClientRect(); return [(e.clientX-r.left)/r.height, (e.clientY-r.top)/r.height]; };
ink.addEventListener("pointerdown", e => {
  if (active !== null || e.button > 0 || pen.down) return;
  e.preventDefault(); active = e.pointerId;
  try { ink.setPointerCapture(active); } catch {}
  lastLift = 0; strokes.push([at(e)]); changed();
});
ink.addEventListener("pointermove", e => { if (e.pointerId === active) addPoint(at(e)); });
const release = e => { if (e.pointerId === active){ active = null; lastLift = 0; changed(); } };
ink.addEventListener("pointerup", release);
ink.addEventListener("pointercancel", release);

/* ---------- drawing ---------- */
function fit(){
  const next = state === "on" && video.videoWidth ? video.videoWidth/video.videoHeight : 4/3;
  if (next !== aspect){
    aspect = next; strokes = []; lastLift = 0; changed();
    stage.style.aspectRatio = aspect;
  }
  stage.style.maxWidth = `calc(72vh * ${aspect})`;   /* portrait phones: do not exceed the screen */
  drawInk();
}
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
let colors = {};
function drawInk(){
  const w = ink.clientWidth, h = ink.clientHeight;
  if (!h) return;
  const d = Math.min(2, devicePixelRatio || 1), W = Math.round(w*d), H = Math.round(h*d);
  if (ink.width !== W || ink.height !== H){ ink.width = W; ink.height = H; }
  const g = ink.getContext("2d");
  g.setTransform(1,0,0,1,0,0); g.clearRect(0,0,W,H); g.setTransform(d*h,0,0,d*h,0,0);
  const live = state === "on";
  g.lineCap = g.lineJoin = "round";
  /* over the video: light trace with a dark edge, readable on any background */
  for (const [width, color] of live ? [[.034,"#101536"],[.022,"#ffb02e"]] : [[.04, colors.pen]]){
    g.lineWidth = width; g.strokeStyle = g.fillStyle = color;
    for (const s of strokes){
      g.beginPath();
      if (s.length === 1){ g.arc(s[0][0], s[0][1], width/2, 0, 7); g.fill(); continue; }
      s.forEach(([x,y],i) => i ? g.lineTo(x,y) : g.moveTo(x,y));
      g.stroke();
    }
  }
  if (live && pen.cursor){
    g.lineWidth = .006; g.strokeStyle = pen.down ? "#ffb02e" : "#fff";
    g.beginPath(); g.moveTo(...pen.thumb); g.lineTo(...pen.index); g.stroke();
    for (const [width,color] of [[.014,"#101536"],[.007, pen.down ? "#ffb02e" : "#fff"]]){
      g.lineWidth = width; g.strokeStyle = color;
      g.beginPath(); g.arc(pen.cursor[0], pen.cursor[1], .03, 0, 7); g.stroke();
    }
    if (pen.down){ g.fillStyle = "#ffb02e"; g.beginPath(); g.arc(...pen.cursor, .018, 0, 7); g.fill(); }
  }
  const left = live && lastLift ? 1 - (performance.now()-lastLift)/NEW_DIGIT_MS : 0;
  $("again").style.width = Math.max(0, left)*100 + "%";
}
function hint(){
  const key = state === "on" ? (pen.down ? "drawing" : !pen.cursor ? "hintShow" : "hintPinch")
            : state === "off" && !strokes.length ? "hintMouse" : null;
  $("overlay").hidden = !key;
  if (key && $("hint").textContent !== t(key)) $("hint").textContent = t(key);
}

/* ---------- verdict ---------- */
for (let d = 0; d < 10; d++)
  $("bars").insertAdjacentHTML("beforeend", `<div class="bar"><span>${d}</span><i><b></b></i><span></span></div>`);
const ranking = p => p.map((v,i) => i).sort((a,b) => p[b]-p[a]);
function drawVerdict(){
  const order = res && ranking(res.p);
  $("guess").textContent = res ? order[0] : "?";
  $("guess").style.opacity = res && res.p[order[0]] >= .6 ? 1 : .45;
  const text = !res ? t("empty") : res.p[order[0]] >= .6 ? t("sure", order[0], pct(res.p[order[0]])) : t("unsure", order[0], order[1]);
  if ($("say").textContent !== text) $("say").textContent = text;
  [...$("bars").children].forEach((b,d) => {
    b.classList.toggle("top", !!res && order[0] === d);
    b.querySelector("b").style.width = (res ? res.p[d]*100 : 0) + "%";
    b.lastChild.textContent = res ? pct(res.p[d]) : "";
  });
}
function drawSees(x){
  const g = $("sees").getContext("2d");
  g.clearRect(0,0,28,28); g.fillStyle = colors.ink;
  if (x) for (let i = 0; i < 784; i++) if (x[i]){ g.globalAlpha = Math.min(1, x[i]); g.fillRect(i%28, i/28|0, 1, 1); }
  g.globalAlpha = 1;
}

/* ---------- glue ---------- */
function labels(){
  $("camera").textContent = t(state === "off" ? "start" : "stop");
}
function render(){
  colors = {ink:css("--ink"), pen:css("--pen")};
  document.documentElement.lang = lang;
  document.title = t("title");
  document.querySelectorAll("[data-t]").forEach(el => el.textContent = t(el.dataset.t));
  $("en").setAttribute("aria-pressed", lang === "en"); $("es").setAttribute("aria-pressed", lang === "es");
  $("theme").textContent = t(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  ink.setAttribute("aria-label", t("inkAlt")); $("sees").setAttribute("aria-label", t("sees"));
  $("foot").textContent = t("foot", Digit.params.toLocaleString(lang === "es" ? "es-ES" : "en-US", {useGrouping:"always"}), pct(Digit.accuracy));
  labels(); say(message); compute(); drawInk();
}
document.documentElement.dataset.theme = store.get("air-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
for (const l of ["en","es"]) $(l).onclick = () => { lang = l; store.set("air-lang", l); render(); };
$("theme").onclick = () => {
  const v = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = v; store.set("air-theme", v); render();
};
$("camera").onclick = () => state === "off" ? startCamera() : stopCamera();
$("undo").onclick = () => { strokes.pop(); lastLift = 0; changed(); };
$("clear").onclick = () => { strokes = []; lastLift = 0; changed(); };
new ResizeObserver(drawInk).observe(stage);
addEventListener("pagehide", stopCamera);
fit(); render();

/* for check.py */
window.air = {PINCH, hand, pen, get strokes(){ return strokes; }, get result(){ return res; },
  get aspect(){ return aspect; }, get state(){ return state; }, get frames(){ return frames; }, get detections(){ return detections; }};
