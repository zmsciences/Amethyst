// app.js: everything the page does. no libraries.
//
// the story is three variables. the page is only ever a picture of them:
//     promptBox.value   what you typed
//     written           what Radium wrote after it
//     running           an AbortController while Radium is writing, otherwise null

"use strict";

const $ = (id) => document.getElementById(id);
const promptBox = $("prompt");
let written = "";
let running = null;
let ready = false; // is any model loaded?

// ---- the page ----

// Radium's text lives in one text node, plus one short-lived <span> per letter that is still
// glowing. we only ever set text, never html, so whatever the model writes can't become a tag.
const settled = document.createTextNode("");
$("written").append(settled);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

function setWritten(text) {
  written = text;
  settled.data = text;
  $("written").replaceChildren(settled);
}

function addWritten(text) {
  written += text;
  if (reducedMotion.matches) {
    settled.data += text;
    return;
  }
  const span = document.createElement("span");
  span.className = "fresh";
  span.textContent = text;
  // a letter that's done glowing moves into `settled`. the browser doesn't promise to report
  // the ends in order, so everything in front of it moves too, always first to last
  span.onanimationend = () => {
    if (!span.isConnected) return; // already moved, or cleared
    let first;
    do {
      first = settled.nextSibling;
      settled.data += first.textContent;
      first.remove();
    } while (first !== span);
  };
  $("written").append(span);
}

function layout() {
  $("yours").textContent = promptBox.value;
  // a textarea doesn't grow by itself: shrink it, ask how tall its text is, set that
  promptBox.style.height = "0";
  promptBox.style.height = promptBox.scrollHeight + "px";
  growCrystals();
}

function updateButtons() {
  $("write").textContent = running ? "Stop" : "Write";
  $("write").classList.toggle("stop", running !== null);
  $("write").disabled = !ready;
  $("continue").disabled = !ready || running !== null || written === "";
  $("copy").disabled = promptBox.value + written === "";
  $("clear").disabled = running !== null || promptBox.value + written === "";
  $("reload").disabled = running !== null;
  promptBox.readOnly = running !== null;
}

function say(text, isProblem = false) {
  $("message").textContent = text;
  $("message").classList.toggle("problem", isProblem);
}

// ---- crystals ----

// crystal number i always looks the same: this turns i into a fixed "random" number from 0 to 1
function noise(i, salt) {
  const x = Math.sin(i * 127.1 + salt * 311.7) * 43758.5453;
  return x - Math.floor(x);
}

const CRYSTAL_GAP = 13; // pixels of page height per crystal

// one crystal, pointing right, drawn as three facets that catch different light. it starts at
// x = -20, inside the rock, where the css cuts it off
function makeCrystal(i, width) {
  const length = width * (0.3 + 0.55 * noise(i, 1) ** 1.5);
  const half = 4 + length * 0.09 + 3 * noise(i, 2); // half its thickness
  const tilt = (noise(i, 3) - 0.5) * 44; // degrees
  const neck = length - half * 1.7; // where the tip starts
  const ridge = half * (noise(i, 4) - 0.5) * 0.7; // the edge facing us
  const facets = [
    [`-20,${-half} ${neck},${-half} ${length},0 ${neck},${ridge} -20,${ridge}`, 74],
    [`-20,${ridge} ${neck},${ridge} ${length},0 ${neck},${half} -20,${half}`, 42],
    [`-20,${-half} ${neck},${-half} ${neck + 2},${-half * 0.55} -20,${-half * 0.55}`, 88],
  ];
  const svg = "http://www.w3.org/2000/svg";
  const place = document.createElementNS(svg, "svg"); // holds the position, <g> animates inside
  place.setAttribute("y", i * CRYSTAL_GAP);
  place.setAttribute("overflow", "visible");
  const g = document.createElementNS(svg, "g");
  for (const [points, light] of facets) {
    const p = document.createElementNS(svg, "polygon");
    p.setAttribute("points", points);
    p.setAttribute("transform", `rotate(${tilt})`);
    p.setAttribute("fill", `hsl(${266 + 14 * noise(i, 5)} 62% ${light - 20 * noise(i, 6)}%)`);
    g.append(p);
  }
  place.append(g);
  return place;
}

// make the row of crystals exactly as tall as Radium's text. because it only depends on that
// height, it's also right after a resize, a clear or a longer prompt
let crystalWidth = 0;
function growCrystals() {
  const box = $("crystals");
  const text = $("written").getBoundingClientRect();
  const page = $("page").getBoundingClientRect();
  if (box.clientWidth !== crystalWidth) {
    crystalWidth = box.clientWidth;
    box.replaceChildren(); // new size, grow them all again
  }
  const count = written === "" ? 0 : Math.max(1, Math.floor(text.height / CRYSTAL_GAP));
  while (box.childElementCount > count) box.lastChild.remove();
  while (box.childElementCount < count) box.append(makeCrystal(box.childElementCount, crystalWidth));
  box.style.top = text.top - page.top + CRYSTAL_GAP + "px";
}

// ---- talking to the server ----

// ask for json. on any failure this throws an Error whose message can be shown as it is
async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (e) {
    if (e.name === "AbortError") throw e; // we pressed stop ourselves
    throw new Error("Can't reach Amethyst. Is it still running in the terminal?");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `The server answered with an error (${response.status}).`);
  }
  return response;
}

function showStatus(s) {
  ready = s.ready;
  $("untrained").hidden = !s.ready || s.trained;
  if (!s.ready) {
    $("status").textContent = "No model loaded.";
  } else {
    const loss = typeof s.val_loss === "number" ? s.val_loss.toFixed(3) : (s.val_loss ?? "unknown");
    const size = (s.params / 1e6).toFixed(s.params < 1e6 ? 3 : 1) + "M parameters";
    const training = s.trained ? `Trained, step ${s.step ?? "unknown"}, val loss ${loss}` : "Step 0, no val loss yet";
    $("status").textContent = `${training}, ${size}, running on ${s.device}`;
    $("top-k").max = s.vocab_size; // the browser lowers the value by itself if it's too big now
    $("max-chars").max = s.max_new_chars;
    showSettings();
  }
  updateButtons();
}

async function start() {
  try {
    const s = await (await request("/api/status")).json();
    showStatus(s);
    if (s.load_error) say(s.load_error, true);
  } catch (e) {
    say(e.message, true);
  }
}

async function reload() {
  $("reload").disabled = true;
  say("Loading the checkpoint.");
  try {
    showStatus(await (await request("/api/reload", { method: "POST" })).json());
    say("Loaded the newest checkpoint.");
  } catch (e) {
    say(ready ? `Still using the same model: ${e.message}` : e.message, true);
  }
  updateButtons();
}

const BROKE_OFF = "The connection broke off. Is Amethyst still running in the terminal?";

// read the stream line by line and hand every line to onEvent as an object. a network chunk
// can end in the middle of a line, so the unfinished rest waits in `buffer` for the next one
async function readLines(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read().catch((e) => {
      throw e.name === "AbortError" ? e : new Error(BROKE_OFF);
    });
    if (done) return;
    const lines = (buffer + value).split("\n");
    buffer = lines.pop();
    lines.forEach((line) => onEvent(JSON.parse(line)));
  }
}

async function write({ keepGoing }) {
  if (running || !ready) return;
  running = new AbortController();
  updateButtons();
  say("Radium is writing.");

  const text = keepGoing ? promptBox.value + written : promptBox.value;
  let gotText = false;
  let note = ""; // about characters it can't read. shown together with the ending
  let ending = null;
  try {
    const response = await request("/api/write", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: running.signal,
      body: JSON.stringify({
        prompt: text,
        temperature: Number($("temperature").value),
        top_k: Number($("top-k").value),
        max_chars: Number($("max-chars").value),
      }),
    });
    // only now, when the server said yes. a "busy" must not cost you the story on the page
    if (!keepGoing) setWritten("");
    layout();
    await readLines(response, (event) => {
      if (event.type === "text") {
        const atBottom = innerHeight + scrollY >= document.documentElement.scrollHeight - 80;
        addWritten(event.text);
        gotText = true;
        growCrystals();
        if (atBottom) scrollTo(0, document.documentElement.scrollHeight);
      } else if (event.type === "unknown") {
        const list = event.chars.map((ch) => `"${ch}"`).join(", ");
        note = `Radium doesn't know these characters, so it reads them as blanks: ${list}. `;
        say(note, true);
      } else if (event.type === "done") {
        ending = event.reason;
      } else if (event.type === "error") {
        throw new Error(event.message);
      }
    });
    if (ending === null) throw new Error(BROKE_OFF);
    if (ending === "length") say(note + "Reached the max new characters. Continue writes more.", note !== "");
    else if (gotText) say(note + "Radium ended the story here.", note !== "");
    else say(note + "Radium thinks the story is already over. Try again or change your text.", note !== "");
  } catch (e) {
    if (e.name === "AbortError") say(note + "Stopped.", note !== "");
    else say(e.message, true);
  }
  running = null;
  updateButtons();
}

// ---- buttons and keys ----

$("write").onclick = () => (running ? running.abort() : write({ keepGoing: false }));
$("continue").onclick = () => write({ keepGoing: true });
$("reload").onclick = reload;

$("clear").onclick = () => {
  promptBox.value = "";
  setWritten("");
  say("");
  layout();
  updateButtons();
  promptBox.focus();
};

$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(promptBox.value + written);
    say("Copied the whole story.");
  } catch {
    say("The browser didn't allow copying. Select the text and copy it by hand.", true);
  }
};

$("settings-toggle").onclick = () => {
  const open = $("settings").hidden;
  $("settings").hidden = !open;
  $("settings-toggle").setAttribute("aria-expanded", open);
};

function showSettings() {
  for (const output of document.querySelectorAll(".setting output")) {
    output.textContent = $(output.htmlFor.value).value;
  }
}
$("settings").oninput = showSettings;

promptBox.oninput = () => {
  layout();
  updateButtons();
};

// a click on the empty part of the page puts the caret at the end of your text
$("page").onclick = (e) => {
  if (e.target !== promptBox && !$("written").contains(e.target)) promptBox.focus();
};

document.onkeydown = (e) => {
  if (e.key === "Escape" && running) running.abort();
  if (e.key !== "Enter" || !(e.ctrlKey || e.metaKey) || e.repeat) return;
  e.preventDefault();
  if (e.shiftKey && written !== "") write({ keepGoing: true });
  else if (!e.shiftKey) write({ keepGoing: false });
};

new ResizeObserver(layout).observe($("sheet"));
showSettings();
layout();
start();
