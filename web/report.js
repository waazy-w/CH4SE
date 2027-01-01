// Render the report's Markdown subset as DOM nodes, never as raw HTML.
function reportTarget(value, base) {
  try {
    const target = new URL(value, base);
    if (value.trim() && ['http:', 'https:'].includes(target.protocol)) return target;
  } catch {
    // Keep the label even if the URL cannot be parsed.
  }
  return null;
}

// Treat prose as a note even when it mentions a filename or cites a URL.
// Keep spaces in file paths, parenthesized page names and quoted titles.
function reportDestination(value) {
  if (value.includes('](')) return null;
  if (!/\s/.test(value.replace(/\([^()]*\)/g, ''))) return { href: value };
  const title = value.match(/\s(?:"([^"]*)"|'([^']*)')$/);
  const href = title ? value.slice(0, title.index).trimEnd() : value;
  if (/[,;]\s/.test(href) ||
      /^(?:www\.|(?:see|refer to|taken from|from|source|adapted from|based on)\s)/i.test(href)) return null;
  const explicitPath = /^(?:https?:\/\/[^\s/]+(?:\/|$)|\.{0,2}\/\S)/i;
  const file = /^[^:?#]+\.(?:png|jpe?g|webp|gif|svg|avif|pdf|csv|md|txt|json|html?)(?:[?#]\S*)?$/i;
  if (!explicitPath.test(href) && !file.test(href)) return null;
  return { href, title: title?.[1] ?? title?.[2] };
}

// Look for the innermost label first. Only recover a stray bracket in
// an image caption when the destination itself identifies an image.
function reportLinks(text) {
  const pattern = /(!?)\[([^\[\]]*)\]\(((?:[^()]|\([^()]*\))*)\)|https?:\/\/\S+/gi;
  const links = [];
  let cursor = 0;
  for (let match; (match = pattern.exec(text));) {
    const [raw, bang, label, value] = match;
    if (value === undefined) continue; // Do not parse link syntax inside a bare URL.
    const destination = reportDestination(value);
    if (!destination) {
      // The note may contain a real link. Resume just inside its opening '('.
      pattern.lastIndex = match.index + raw.indexOf('](') + 2;
      continue;
    }
    const link = { ...destination, image: !!bang, label, start: match.index, end: match.index + raw.length };
    if (!link.image && /\.(?:png|jpe?g|webp|gif|svg|avif)(?:[?#].*)?$/i.test(link.href)) {
      const prefix = text.slice(cursor, link.start).match(/!\[([^\[\]]+)$/);
      if (prefix) {
        link.start -= prefix[0].length;
        link.image = true;
        link.label = prefix[1] + '[' + label;
      }
    }
    links.push(link);
    cursor = link.end;
  }
  return links;
}

// Scan only text outside links. Pair delimiters before rendering so an
// unmatched opener stays literal and **The __init__ file** stays intact.
function reportBold(text, links) {
  const open = new Map();
  const spans = [];
  const markers = /https?:\/\/\S+|(?<!\*)\*\*(?!\*\*)|(?<!_)__(?!__)/gi;
  let nextLink = 0;
  for (let match; (match = markers.exec(text));) {
    while (links[nextLink]?.end <= match.index) nextLink++;
    const link = links[nextLink];
    if (link && match.index >= link.start) {
      markers.lastIndex = link.end;
      continue;
    }
    let marker = match[0];
    let index = match.index;
    if (marker.length > 2) {
      // A bare URL may include the closing marker and punctuation.
      const tail = marker.match(/(?:(?<!\*)\*\*|(?<!_)__)(?=[.,;:!?…’”"')\]}]*$)/u);
      if (!tail) continue;
      index += tail.index;
      marker = tail[0];
    }
    const left = text[index - 1] || '';
    const right = text[index + 2] || '';
    const closes = /\S/.test(left) && !/[\p{L}\p{N}_*/\\]/u.test(right)
      && !(right === '.' && /\w/.test(text[index + 3] || ''));
    // Triple stars may start a bold value but cannot close the previous
    // one in a significance legend. Keep blanks before units literal.
    const boundary = !left || /[\s([{“‘–—]/u.test(left) || links[nextLink - 1]?.end === index
      || (marker === '**' && /["']/.test(left) && (index === 1 || /\s/.test(text[index - 2])));
    const blank = marker === '__' && (/[°%‰/\\]/.test(right)
      || (/[-.:,;]/.test(right) && text.startsWith(marker, index + 3)));
    if (open.has(marker) && closes) {
      spans.push({ start: open.get(marker), close: index });
      open.delete(marker);
    } else if (index === match.index && boundary && /\S/.test(right) && !blank) {
      open.set(marker, index);
    }
  }
  return spans.sort((a, b) => a.start - b.start);
}

function reportInline(parent, text, base) {
  const links = reportLinks(text);
  const spans = reportBold(text, links);
  let cursor = 0;
  let next = 0;

  // Walk the links once, writing each to its containing paragraph or bold span.
  function writeThrough(target, end) {
    while (next < links.length && links[next].start < end) {
      const link = links[next++];
      const before = text.slice(cursor, link.start);
      // Omit only the whitespace between two adjacent figures.
      if (before && (!link.image || before.trim() || target.lastElementChild?.localName !== 'figure')) {
        target.append(before);
      }
      cursor = link.end;
      if (link.image) {
        target.append(reportPicture(link.label, link.href, base));
        continue;
      }
      const url = reportTarget(link.href, base);
      const node = document.createElement(url ? 'a' : 'span');
      if (url) node.href = url.href;
      if (link.title) node.title = link.title;
      node.textContent = link.label;
      target.append(node);
    }
    if (cursor < end) target.append(text.slice(cursor, end));
  }

  for (const {start, close} of spans) {
    if (start < cursor) continue; // Nested emphasis stays literal.
    writeThrough(parent, start);
    cursor = start + 2;
    const strong = document.createElement('strong');
    writeThrough(strong, close);
    parent.append(strong);
    cursor = close + 2;
  }
  writeThrough(parent, text.length);
}

function reportPicture(label, href, base) {
  const target = reportTarget(href, base);
  const figure = document.createElement('figure');
  const caption = document.createElement('figcaption');
  caption.textContent = label;
  figure.append(caption);
  if (target?.origin !== location.origin) {
    caption.textContent += ' unavailable';
    return figure;
  }
  const image = new Image();
  image.alt = label;
  image.onerror = () => {
    image.remove();
    caption.textContent += ' unavailable';
  };
  figure.prepend(image);
  image.src = target.href;
  return figure;
}

function reportCells(line) {
  // Keep pathological rows readable without creating thousands of DOM cells.
  const cells = line.replace(/^\||\|$/g, '').split(/(?<!\\)\|/, 257);
  if (cells.length > 256) return [line];
  return cells.map(cell => cell.trim().replace(/\\\|/g, '|'));
}

function reportContent(markdown, url) {
  const content = document.createDocumentFragment();
  const lines = markdown.split(/\r?\n/).map(line => line.trim());
  const listItem = /^([-*+]|\d{1,9}\.)\s+(.+)/;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line) continue;
    if (line.startsWith('![')) {
      reportInline(content, line, url);
      continue;
    }
    if (line.includes('|') && lines[i + 1]?.includes('|') &&
        reportCells(lines[i + 1]).every(cell => /^:?-+:?$/.test(cell))) {
      const table = document.createElement('table');
      const header = table.createTHead().insertRow();
      for (const cell of reportCells(line)) {
        const th = document.createElement('th');
        th.scope = 'col';
        reportInline(th, cell, url);
        header.append(th);
      }
      const body = table.createTBody();
      i++;
      while (lines[i + 1]?.includes('|')) {
        const row = body.insertRow();
        for (const cell of reportCells(lines[++i])) reportInline(row.insertCell(), cell, url);
      }
      const wrapper = document.createElement('div');
      wrapper.className = 'table-wrap';
      wrapper.append(table);
      content.append(wrapper);
      continue;
    }
    const item = line.match(listItem);
    if (item) {
      const type = item[1].endsWith('.') ? 'ol' : 'ul';
      let list = content.lastElementChild;
      if (list?.localName !== type || !lines[i - 1]) {
        list = document.createElement(type);
        content.append(list);
      }
      const li = document.createElement('li');
      if (type === 'ol') {
        li.value = Number(item[1].slice(0, -1));
        // Reserve room for the written number even when the first word is a URL.
        li.style.marginInlineStart = (item[1].length + 1) + 'ch';
      }
      reportInline(li, item[2], url);
      list.append(li);
      continue;
    }
    const heading = line.match(/^(#{1,5})\s+(.+)/);
    const node = document.createElement(heading ? 'h' + (heading[1].length + 1) : 'p');
    reportInline(node, heading ? heading[2] : line, url);
    content.append(node);
  }
  return content;
}

let reportRequest = 0;
async function loadReport(site) {
  const request = ++reportRequest;
  const report = document.querySelector('#report');
  const read = document.querySelector('#read');
  report.hidden = read.hidden = true;
  if (!site?.report) return;
  try {
    const response = await fetch('../data/' + site.report);
    if (!response.ok) return;
    const text = await response.text();
    if (request !== reportRequest || !text.trim()) return;
    document.querySelector('#paper').replaceChildren(reportContent(text, response.url));
    read.onclick = event => {
      event.preventDefault();
      report.scrollIntoView();
      document.querySelector('#print').focus({preventScroll: true});
    };
    report.hidden = read.hidden = false;
  } catch {
    // The satellite comparison still works if the report is unavailable.
  }
}
document.querySelector('#print').onclick = () => window.print();
