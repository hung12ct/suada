import { markdown } from "/markdown.js";

const $ = (id) => document.getElementById(id);
const SUGGESTIONS = [
  ["Compare async runtimes and save a report", false],
  ["Plan a comparison of async runtimes", true],
  ["Remember that I prefer metric units", false],
];

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

// The session lives in the address, so a reload keeps it.
function session() {
  if (!/^#[0-9a-zA-Z-]{8,64}$/.test(location.hash)) {
    history.replaceState(null, "", `#${crypto.randomUUID()}`);
  }
  return location.hash.slice(1);
}

async function load(path) {
  const response = await fetch(`${path}?session_id=${session()}`);
  if (!response.ok) throw new Error(await problem(response));
  return response.json();
}

async function problem(response) {
  const text = await response.text();
  try {
    return JSON.parse(text).error ?? text;
  } catch {
    return text || `HTTP ${response.status}`;
  }
}

// ---- Side panels ----

function fill(node, items, empty) {
  node.replaceChildren(...(items.length ? items : [el("span", "empty", empty)]));
}

function showTasks(tasks) {
  fill($("tasks"), tasks.map((t) => el("li", t.status, t.title)), "The agent has planned nothing yet.");
}

function showMemory(facts) {
  fill($("memory"), facts.flatMap((f) => [el("dt", "", f.key), el("dd", "", f.value)]), "Nothing remembered in this session.");
}

const seconds = (ms) => (ms < 1000 ? `${ms.toFixed(ms < 10 ? 1 : 0)} ms` : `${(ms / 1000).toFixed(1)} s`);

function showTrace(spans) {
  const root = spans.findLast((s) => s.parent === null && s.name === "agent.run");
  if (!root) return fill($("trace"), [], "Ask something to see where the time goes.");
  const depth = new Map([[root.id, 0]]);
  const rows = [];
  for (const span of spans) {
    if (span !== root && !depth.has(span.parent)) continue;
    const level = span === root ? 0 : depth.get(span.parent) + 1;
    depth.set(span.id, level);
    const kind = span.name.replace("agent.", "");
    const failed = span.fields["suada.outcome"] === "error";
    const bar = el("div", `bar ${kind}${failed ? " error" : ""}`);
    const total = Math.max(root.duration_ms, 1);
    bar.style.left = `${Math.min(((span.start_ms - root.start_ms) / total) * 100, 99)}%`;
    bar.style.width = `${Math.min((span.duration_ms / total) * 100, 100)}%`;
    const label = el("span", "label", kind === "approval" ? `approval ${span.fields["gen_ai.tool.name"]}` : span.fields["otel.name"] ?? kind);
    label.style.paddingLeft = `${level * 10}px`;
    const row = el("div", "span", label, el("span", "ms", seconds(span.duration_ms)), el("div", "track", bar));
    row.title = Object.entries(span.fields).map(([k, v]) => `${k}: ${v}`).join("\n");
    rows.push(row);
  }
  fill($("trace"), rows, "");
}

// Which opening of a session is on screen: what loads for an earlier one
// is dropped when it arrives.
let view = 0;

async function refresh() {
  const mine = view;
  const [tasks, facts, spans] = await Promise.all([load("/api/tasks"), load("/api/memory"), load("/api/traces")]);
  if (view !== mine) return;
  showTasks(tasks);
  showMemory(facts);
  showTrace(spans);
}

// ---- Questions ----

function showQuestions(open) {
  $("questions").replaceChildren(...open.map(question));
}

function question(q) {
  const who = q.source ? `${q.source.replaceAll("subagent:", "")} wants` : "The agent wants";
  const title = q.is_plan ? "Does this plan stand?" : `${who} to run ${q.tool}`;
  const detail = el("div", "detail", q.is_plan ? el("div", "answer", markdown(q.detail)) : el("pre", "", pretty(q.detail)));
  const yes = el("button", "primary", "Approve");
  const no = el("button", "", "Deny");
  const problemLine = el("span", "failure");
  const answer = async (approved) => {
    yes.disabled = no.disabled = true;
    try {
      const response = await post("/api/approve", { session_id: session(), id: q.id, approved });
      if (!response.ok) throw new Error(await problem(response));
      if (q.is_plan) {
        if (approved) refresh().catch(console.error);
        else running?.turn.note("failure", "The plan was denied");
      }
    } catch (err) {
      problemLine.textContent = err.message;
      yes.disabled = no.disabled = false;
    }
  };
  yes.onclick = () => answer(true);
  no.onclick = () => answer(false);
  return el("div", "question", el("h3", "", title), detail, el("div", "row", yes, no, problemLine));
}

function pretty(json) {
  try {
    const args = JSON.parse(json);
    return Object.entries(args).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`).join("\n");
  } catch {
    return json;
  }
}

const post = (path, body, signal) =>
  fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });

// ---- The conversation ----

const totals = { turns: 0, calls: 0, tokens: 0 };
function count(name, by) {
  totals[name] += by;
  $(name).textContent = totals[name].toLocaleString();
}

// Whether the user is at the end of the conversation, to be kept there.
let following = true;
$("log").onscroll = () => {
  const log = $("log");
  following = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
};
function follow() {
  if (following) $("log").scrollTop = $("log").scrollHeight;
}

function append(node) {
  $("log").append(node);
  follow();
}

/** One answer being written: the steps taken, then the text. */
class Turn {
  constructor() {
    this.steps = el("div", "steps");
    this.answer = el("div", "answer");
    this.text = "";
    this.node = el("article", "turn", this.steps, this.answer);
    append(this.node);
  }

  on(event) {
    const { type, source, payload } = event;
    // A worker's own answer, usage and end are its caller's tool result.
    if (type === "usage") count("tokens", payload.usage.total_tokens);
    else if (type === "tool_call") this.step(payload, source);
    else if (type === "tool_progress") this.note("thought", `${payload.name}: ${payload.message}`);
    else if (type === "hitl_denied") this.note("failure", `${payload.tool} was denied`);
    else if (type === "hitl_timed_out") this.note("failure", `${payload.tool}: nobody answered in time`);
    else if (source) return;
    else if (type === "content") this.write(payload.text);
    else if (type === "thought") this.note("thought", payload.message);
    else if (type === "tool_call_ready") this.settle();
    else if (type === "reflected") { this.text = ""; this.write(payload.text); }
    else if (type === "task_list") showTasks(payload.tasks);
    else if (type === "limit_exhausted") this.note("failure", `Stopped early: ${payload.kind} limit reached`);
    else if (type === "error") this.note("failure", payload.message);
    follow();
  }

  // Text before a tool call was narration, not the answer.
  settle() {
    if (this.text.trim()) this.note("thought", this.text.trim());
    this.text = "";
    this.answer.replaceChildren();
  }

  write(text) {
    this.text += text;
    // At most one render a frame, however fast the words come.
    this.frame ??= requestAnimationFrame(() => {
      this.frame = undefined;
      this.answer.replaceChildren(markdown(this.text));
      follow();
    });
  }

  note(className, text) {
    this.steps.append(el("div", className, text));
    follow();
  }

  step(call, source) {
    count("calls", 1);
    const who = source ? [el("span", "who", source.replaceAll("subagent:", ""))] : [];
    const args = pretty(call.args);
    const summary = el("summary", "", ...who, el("code", "", call.name), el("span", "hint", args.split("\n")[0]));
    this.steps.append(el("details", "step", summary, el("pre", "", args)));
  }
}

async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const frames = buffer.split("\n\n");
    buffer = frames.pop();
    for (const frame of frames) {
      // The server writes one data line a frame; the rest are comments.
      if (frame.startsWith("data: ")) yield JSON.parse(frame.slice(6));
    }
  }
}

let running = null;
let loading = true;

async function send(message, planMode) {
  $("welcome")?.remove();
  following = true;
  append(el("div", "user", message));
  const turn = new Turn();
  const control = new AbortController();
  const mine = { control, turn, session: session() };
  running = mine;
  busy(true);
  const start = performance.now();
  const clock = setInterval(() => ($("elapsed").textContent = seconds(performance.now() - start)), 100);
  let ended = false;
  // Whether the agent took the message, rather than refusing it.
  let taken = false;
  try {
    const request = { session_id: mine.session, message, plan_mode: planMode };
    let response = await post("/api/chat", request, control.signal);
    // The server may not have noticed yet that the last answer was stopped.
    for (let tries = 0; response.status === 409 && tries < 5; tries++) {
      await new Promise((wake) => setTimeout(wake, 200));
      response = await post("/api/chat", request, control.signal);
    }
    if (!response.ok) throw new Error(await problem(response));
    for await (const event of events(response.body)) {
      if (running !== mine) return;
      if (!taken && event.type !== "error") {
        taken = true;
        count("turns", 1);
      }
      if (event.type === "prompts") showQuestions(event.payload);
      else turn.on(event);
      ended ||= !event.source && (event.type === "done" || event.type === "error");
    }
    if (!ended) throw new Error("The connection closed before the answer was finished.");
  } catch (err) {
    turn.note("failure", control.signal.aborted ? "Stopped." : err.message);
  } finally {
    clearInterval(clock);
    // Another session may be on screen by now.
    if (running === mine) {
      running = null;
      busy(false);
      showQuestions([]);
      if (!taken && !control.signal.aborted) $("message").value ||= message;
      // The run's span closes as its stream does, a moment after this.
      setTimeout(() => refresh().catch(console.error), 100);
    }
  }
}

function busy(yes) {
  $("send").hidden = yes;
  $("stop").hidden = !yes;
}

async function open() {
  const mine = ++view;
  loading = true;
  running?.control.abort();
  running = null;
  busy(false);
  for (const name of Object.keys(totals)) count(name, -totals[name]);
  $("elapsed").textContent = "–";
  showQuestions([]);
  showTasks([]);
  showMemory([]);
  showTrace([]);
  $("log").replaceChildren();
  following = true;
  try {
    const said = await load("/api/history");
    if (view !== mine) return;
    if (!said.length) $("log").append(welcome);
    for (const { role, text, aside } of said) {
      if (role === "user") append(el("div", "user", text));
      else if (aside) append(el("div", "steps", el("div", "thought", text)));
      else append(el("div", "answer", markdown(text)));
    }
    await refresh();
  } catch (err) {
    if (view === mine) append(el("p", "failure", `This session could not be loaded: ${err.message}`));
  } finally {
    if (view === mine) loading = false;
  }
}

const welcome = $("welcome");
for (const [text, plan] of SUGGESTIONS) {
  const button = el("button", "", text);
  button.type = "button";
  button.onclick = () => send(text, plan);
  $("suggestions").append(button);
}

$("composer").onsubmit = (event) => {
  event.preventDefault();
  const message = $("message").value.trim();
  if (!message || running || loading) return;
  $("message").value = "";
  send(message, $("plan").checked);
};
$("message").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
};
$("stop").onclick = () => running?.control.abort();
$("new").onclick = () => (location.hash = crypto.randomUUID());
window.onhashchange = open;

await open();

const response = await fetch("/api/info");
if (!response.ok) throw new Error(await problem(response));
const info = await response.json();
$("model").textContent = info.model;
$("tools").replaceChildren(
  ...info.tools.map((tool) => {
    const item = el("li", "", tool.name, ...(tool.needs_approval ? [el("span", "tag", "asks first")] : []));
    item.title = tool.description;
    return item;
  }),
);
