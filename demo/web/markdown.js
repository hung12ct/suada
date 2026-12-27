// The markdown models write, as DOM nodes. Text only ever goes in as text,
// so nothing a model or a web page says can become markup.
//
// It is rendered again on every frame while an answer streams, and it can
// quote anything: every pattern here has to be linear.

const URL_PATTERN = String.raw`https?:\/\/(?:[^\s<>()]|\([^\s<>()]{0,200}\))+`;
const INLINE = new RegExp(
  [
    "(`[^`]+`)",
    String.raw`\*\*([^\s*](?:[^*]|\*(?!\*))*)\*\*`,
    String.raw`(?<![\w*])\*([^\s*](?:[^*]*[^\s*])?)\*(?![\w*])`,
    String.raw`\[([^\][]{1,500})\]\((${URL_PATTERN})\)`,
    `(${URL_PATTERN})`,
  ].join("|"),
  "gi",
);

function el(tag, ...children) {
  const node = document.createElement(tag);
  node.append(...children);
  return node;
}

function inline(text) {
  const out = document.createDocumentFragment();
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    out.append(text.slice(at, m.index));
    at = m.index + m[0].length;
    const [, code, strong, em, label, href, bare] = m;
    if (code) out.append(el("code", code.slice(1, -1)));
    else if (strong) out.append(el("strong", inline(strong)));
    else if (em) out.append(el("em", inline(em)));
    else if (label) out.append(link(label, href));
    else {
      // The sentence's punctuation, not the address's.
      const end = bare.length - /[.,;:!?'"*]*$/.exec(bare.slice(-8))[0].length;
      out.append(link(bare.slice(0, end), bare.slice(0, end)), bare.slice(end));
    }
  }
  out.append(text.slice(at));
  return out;
}

function link(text, href) {
  const a = el("a", text);
  a.href = href;
  a.target = "_blank";
  a.rel = "noreferrer";
  return a;
}

const FENCE = /^\s*```/;
const HEADING = /^(#{1,6})(?=\s)/;
const ITEM = /^(\s*)(?:[-*+]|(\d{1,9})[.)])(?=\s)/;
const isBreak = (line) => /^([-*_])\1\1+$/.test(line.replace(/\s/g, ""));
const isRule = (line = "") => line.includes("|") && line.includes("-") && /^[\s:|-]+$/.test(line);
const isTable = (lines, i) => lines[i].includes("|") && isRule(lines[i + 1]);
const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

const startsBlock = (lines, i) =>
  !lines[i].trim() || FENCE.test(lines[i]) || HEADING.test(lines[i]) || lines[i].startsWith(">") ||
  ITEM.test(lines[i]) || isBreak(lines[i]) || isTable(lines, i);

// Each reads one block from line `i` and says where the next one starts.

function fence(lines, i) {
  const code = [];
  for (i++; i < lines.length && !FENCE.test(lines[i]); i++) code.push(lines[i]);
  return [el("pre", el("code", code.join("\n"))), i + 1];
}

function quote(lines, i) {
  const words = [];
  for (; i < lines.length && lines[i].startsWith(">"); i++) words.push(lines[i].slice(1).trim());
  return [el("blockquote", inline(words.join(" "))), i];
}

function table(lines, i) {
  const head = el("tr", ...cells(lines[i]).map((c) => el("th", inline(c))));
  const body = el("tbody");
  for (i += 2; i < lines.length && lines[i].includes("|"); i++) {
    body.append(el("tr", ...cells(lines[i]).map((c) => el("td", inline(c)))));
  }
  const wrap = el("div", el("table", el("thead", head), body));
  wrap.className = "table";
  return [wrap, i];
}

function list(lines, i) {
  const [, { length: indent }, number] = ITEM.exec(lines[i]);
  const node = el(number ? "ol" : "ul");
  if (number) node.start = Number(number);
  while (i < lines.length) {
    const item = ITEM.exec(lines[i]);
    if (!item || isBreak(lines[i])) {
      // A blank line may stand between two items.
      if (!lines[i].trim() && ITEM.test(lines[i + 1] ?? "")) {
        i++;
        continue;
      }
      // A longer item goes on, indented, on the next line.
      if (!/^\s+\S/.test(lines[i]) || FENCE.test(lines[i])) break;
      node.lastChild.append(" ", inline(lines[i].trim()));
      i++;
    } else if (item[1].length > indent + 1) {
      const [nested, next] = list(lines, i);
      node.lastChild.append(nested);
      i = next;
    } else if (item[1].length < indent || !item[2] !== !number) {
      break;
    } else {
      node.append(el("li", inline(lines[i].slice(item[0].length).trim())));
      i++;
    }
  }
  return [node, i];
}

function paragraph(lines, i) {
  const words = [lines[i]];
  for (i++; i < lines.length && !startsBlock(lines, i); i++) words.push(lines[i]);
  return [el("p", inline(words.join(" "))), i];
}

function block(lines, i) {
  const line = lines[i];
  const heading = HEADING.exec(line);
  if (FENCE.test(line)) return fence(lines, i);
  if (heading) {
    const level = Math.min(Math.max(heading[1].length, 2), 4);
    return [el(`h${level}`, inline(line.slice(heading[0].length).trim())), i + 1];
  }
  if (line.startsWith(">")) return quote(lines, i);
  if (isBreak(line)) return [el("hr"), i + 1];
  if (ITEM.test(line)) return list(lines, i);
  if (isTable(lines, i)) return table(lines, i);
  return paragraph(lines, i);
}

export function markdown(text) {
  const out = document.createDocumentFragment();
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; ) {
    if (!lines[i].trim()) {
      i++;
      continue;
    }
    const [node, next] = block(lines, i);
    out.append(node);
    i = next;
  }
  return out;
}
