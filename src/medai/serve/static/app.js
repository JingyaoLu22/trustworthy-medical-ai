"use strict";

const $ = (id) => document.getElementById(id);
const MARK = "M50 8c25-3 43 15 42 42-1 26-20 43-43 41C24 89 7 72 8 48 9 25 27 8 56 6";
let conversation = null;
let photo = null;
let samplePhoto = null;  // only in demo mode

/** Create an element. Text is always set as text, so nothing from the server can become markup. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

// --- Photo -------------------------------------------------------------------------------------

function choosePhoto(file) {
  if (photo) URL.revokeObjectURL(photo.url);
  photo = file ? { file, url: URL.createObjectURL(file) } : null;
  const lens = $("lens-small");
  lens.classList.toggle("filled", Boolean(photo));
  lens.style.backgroundImage = photo ? `url(${photo.url})` : "";
  $("drop-photo").hidden = !photo;
  $("photo").value = "";
  if (photo) $("message").focus();
}

function photoLens(url) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", MARK);
  path.setAttribute("pathLength", "1");
  svg.append(path);
  const lens = el("span", { className: "lens photo", role: "img", ariaLabel: "Your photo" }, svg);
  lens.style.backgroundImage = `url(${url})`;
  return lens;
}

// --- One turn ----------------------------------------------------------------------------------

function startTurn(message, sentPhoto) {
  const lens = sentPhoto ? photoLens(sentPhoto.url) : null;
  const waiting = el("p", { className: "waiting", textContent: "Working on it" });
  const answer = el("div", { className: "answer" }, waiting);
  const steps = el("ol");
  const record = el("details", { className: "record", open: matchMedia("(min-width: 56rem)").matches },
    el("summary", { textContent: "How this answer was made" }), steps);
  const said = el("div", {}, el("p", { textContent: message }));
  const question = el("div", { className: "question" }, lens, said);
  const turn = el("section", { className: "turn" }, question, answer, record);
  $("start").hidden = true;
  $("log").append(turn);
  turn.scrollIntoView({ block: "end" });
  return { turn, answer, steps, waiting, lens, said, ms: 0, modelCalls: 0 };
}

const TOOL_WORDS = {
  classify_lesion: "Checked the photo",
  search_notes: "Searched the notes",
  refer_to_clinician: "Suggested a referral",
};

function showStep(view, step) {
  view.ms += step.ms;
  let title = "", detail = step.detail;
  if (step.kind === "model") {
    if (step.name !== "offline") view.modelCalls += 1;
    if (step.detail.startsWith("Chose ")) return;  // the tool that it chose gets its own line
    title = step.ok ? "Wrote a reply" : "The language model did not answer";
    detail = "";
  } else if (step.kind === "tool") {
    title = TOOL_WORDS[step.name] || step.name;
    if (step.query) title += ` for “${step.query}”`;
    if (step.by === "rules") title += " (safety rules)";
  } else {
    title = step.ok ? "Passed the safety rules" : "The safety rules rejected this reply";
    if (step.ok) detail = "";
  }
  const kind = step.ok ? (step.kind === "check" || step.by === "rules" ? "rules" : "") : "failed";
  view.steps.append(el("li", { className: kind }, title, detail ? el("small", { textContent: detail }) : null));
}

function sourceLinks(sources) {
  const seen = {};
  return sources.flatMap((source, i) => {
    const site = new URL(source).hostname.replace("www.", "");
    seen[site] = (seen[site] || 0) + 1;
    const name = seen[site] > 1 ? `${site} (${seen[site]})` : site;
    return [i ? ", " : "", el("a", { href: source, target: "_blank", rel: "noreferrer", textContent: name })];
  });
}

function showReply(view, reply) {
  const url = Object.fromEntries(reply.citations.map((c) => [c.ref, c.sources[0]]));
  const text = el("p");
  for (const part of reply.text.replaceAll("**", "").split(/(\[\d+(?:\s*,\s*\d+)*\])/)) {
    const refs = /^\[[\d,\s]+\]$/.test(part) ? part.match(/\d+/g).filter((n) => url[n]) : [];
    if (!refs.length) text.append(part.replace(/ $/, ""));  // no gap before a citation
    for (const n of refs) {
      text.append(el("a", { className: "cite", href: url[n], target: "_blank", rel: "noreferrer",
        textContent: `[${n}]`, ariaLabel: `Source ${n}` }));
    }
  }
  view.waiting.remove();
  view.answer.append(text);
  if (reply.citations.length) {
    view.answer.append(el("ul", { className: "sources" }, ...reply.citations.map((c) =>
      el("li", {}, `[${c.ref}] ${c.title}, from `, ...sourceLinks(c.sources)))));
  }
  const seconds = view.ms < 100 ? "under 0.1 s" : `${(view.ms / 1000).toFixed(1)} s`;
  const calls = view.modelCalls ? `, ${view.modelCalls} model call${view.modelCalls === 1 ? "" : "s"}` : "";
  view.steps.after(el("p", { className: "total", textContent: `Took ${seconds}${calls}` }));
  if (view.lens && reply.photo) {
    // Shown by the page itself, so the result is right whatever the reply says about it.
    view.said.append(el("p", { className: "result", textContent: `${reply.photo.result}. Not a diagnosis.` }));
    view.lens.classList.add("marked");
    view.lens.classList.toggle("alert", reply.reasons.length > 0);
  }
}

function showOffer(view, offer) {
  const yes = el("button", { type: "button", className: "yes", textContent: "Send referral" });
  const no = el("button", { type: "button", textContent: "Not now" });
  const buttons = el("div", { className: "buttons" }, yes, no);
  const card = el("div", { className: "offer" },
    el("h3", { textContent: "Would you like a clinician to look at this?" }),
    el("ul", {}, ...offer.reasons.map((r) => el("li", { textContent: r }))),
    el("p", { className: "fine", textContent:
      `A referral would contain your message (“${offer.message}”)` +
      (offer.photo ? `, the photo result (${offer.photo.result.toLowerCase()})` : "") +
      " and the reasons above. In this demo it is only saved on this server and reaches no clinic." }),
    buttons);
  const answer = async (approve) => {
    yes.disabled = no.disabled = true;
    try {
      const response = await fetch(`/chat/${conversation}/referral`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ approve }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail);
      buttons.replaceWith(el("p", { role: "status", textContent: result.status === "sent"
        ? `Referral ${result.number} saved.`
        : "No referral sent. If the spot worries you, see a clinician anyway." }));
    } catch (error) {
      yes.disabled = no.disabled = false;
      card.append(el("p", { className: "error", role: "alert", textContent: error.message }));
    }
  };
  yes.addEventListener("click", () => answer(true));
  no.addEventListener("click", () => answer(false));
  view.answer.append(card);
}

function showError(view, message) {
  view.waiting.remove();
  view.answer.append(el("p", { className: "error", role: "alert", textContent: message }));
}

// --- Talking to the server ---------------------------------------------------------------------

async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) yield JSON.parse(event.replace(/^data: /, ""));
  }
}

async function ask(message) {
  const sent = photo;
  photo = null;  // keep the picture on screen, but do not send it twice
  choosePhoto(null);
  $("message").value = "";
  $("send").disabled = true;
  const view = startTurn(message, sent);
  const body = new FormData();
  body.append("message", message);
  if (conversation) body.append("conversation", conversation);
  if (sent) body.append("photo", sent.file);
  try {
    const response = await fetch("/chat", { method: "POST", body });
    if (!response.ok) {
      const problem = (await response.json().catch(() => ({}))).detail;
      throw new Error(typeof problem === "string" ? problem : "The server did not accept this message.");
    }
    for await (const event of readEvents(response)) {
      if (event.type === "conversation") conversation = event.id;
      if (event.type === "step") showStep(view, event);
      if (event.type === "reply") showReply(view, event);
      if (event.type === "referral_offer") showOffer(view, event);
      if (event.type === "error") showError(view, event.message);
      view.answer.lastElementChild.scrollIntoView({ block: "nearest" });
    }
  } catch (error) {
    showError(view, error instanceof TypeError ? "The server cannot be reached. Check that it is running." : error.message);
  } finally {
    $("send").disabled = false;
    if (matchMedia("(hover: hover)").matches) $("message").focus();  // no keyboard popping up on phones
  }
}

$("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const message = $("message").value.trim() || (photo ? "What is this spot?" : "");
  if (message && !$("send").disabled) ask(message);
});
$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("ask").requestSubmit();
  }
});
$("photo").addEventListener("change", (event) => choosePhoto(event.target.files[0]));
$("drop-photo").addEventListener("click", () => choosePhoto(null));
$("examples").addEventListener("click", (event) => {
  if (!event.target.matches("button") || $("send").disabled) return;
  if (event.target.parentElement.id === "sample") choosePhoto(samplePhoto);
  ask(event.target.textContent);
});

/** Demo mode offers a drawn photo, so that one click shows the whole flow. */
async function offerSample() {
  const picture = await (await fetch("/static/sample.jpg")).blob();
  samplePhoto = new File([picture], "sample.jpg", { type: picture.type });
  $("sample").hidden = false;
}

fetch("/health").then((r) => r.json()).then((h) => {
  const parts = [h.llm === "offline" ? "No language model: answers are quoted from the notes." : `Language model: ${h.llm}.`];
  if (h.classifier === "demo") parts.push("Every photo gets the same made-up result.");
  if (!h.classifier) parts.push("No photo model is loaded.");
  $("mode").textContent = parts.join(" ");
  if (h.classifier === "demo") return offerSample();
}).catch(() => { $("mode").textContent = "The server cannot be reached."; });
