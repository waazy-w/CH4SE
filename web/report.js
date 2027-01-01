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

// Resolve bold spans before rendering. An unmatched opener stays literal,
// and a complete outer span keeps identifiers like __init__ intact.
function reportBold(text, tokens) {
  const open = new Map();
  const pairs = new Map();
  for (const match of tokens) {
    if (match[3] !== undefined) continue; // Link or picture
    let marker = match[0];
    let index = match.index;
    if (marker.length > 2) {
      // The bare URL token may include the closing marker and punctuation.
      const tail = marker.match(/(?:(?<!\*)\*\*|(?<!_)__)(?=[.,;:!?…’”"')\]}]*$)/u);
      if (!tail) continue;
      index += tail.index;
      marker = tail[0];
    }
    const left = text[index - 1] || '';
    const right = text[index + 2] || '';
    const closes = /\S/.test(left) && !/[\p{L}\p{N}_/\\]/u.test(right)
      && !(right === '.' && /\w/.test(text[index + 3] || ''));
    if (open.has(marker) && closes) {
      pairs.set(open.get(marker), index);
      open.delete(marker);
    } else if (index === match.index && !/[\p{L}\p{N}_/\\]/u.test(left) && /\S/.test(right)) {
      open.set(marker, index);
    }
  }
  return pairs;
}

function reportInline(parent, text, base) {
  // Match only isolated double markers. Longer runs are fill-in lines or
  // literal symbols. A stray "![" before prose must not eat the next link.
  const pattern = /(?:!\[((?:[^\s\[\]][^\[\]]*\[)?[^\[\]]*)\]|\[([^\[\]]*)\])\(((?:[^()]|\([^()]*\))*)\)|https?:\/\/\S+|(?<!\*)\*\*(?!\*)|(?<!_)__(?!_)/gi;
  const tokens = [...text.matchAll(pattern)];
  const pairs = reportBold(text, tokens);
  let cursor = 0;
  let target = parent;
  let boldEnd = -1;

  function flush(end) {
    if (cursor < end) target.append(text.slice(cursor, end));
    cursor = end;
  }
  for (const match of tokens) {
    const [raw, caption, label, destination] = match;
    const end = match.index + raw.length;
    if (destination === undefined) {
      if (boldEnd >= match.index && boldEnd < end) {
        flush(boldEnd);
        cursor += 2;
        target = parent;
        boldEnd = -1;
      } else if (boldEnd < 0 && pairs.has(match.index)) {
        flush(match.index);
        cursor += 2;
        target = document.createElement('strong');
        parent.append(target);
        boldEnd = pairs.get(match.index);
      }
      continue;
    }

    const title = destination.match(/\s(?:"([^"]*)"|'([^']*)')$/);
    const href = title ? destination.slice(0, title.index).trimEnd() : destination;
    // Keep prose like "[ppb](see table 2)" intact while allowing spaces in paths.
    if (caption === undefined && /\s/.test(href) && !/[/.]/.test(href)) continue;
    // Omit only the whitespace between two adjacent figures.
    if (caption === undefined || target.lastElementChild?.localName !== 'figure' || text.slice(cursor, match.index).trim()) {
      flush(match.index);
    }
    cursor = end;
    if (caption !== undefined) {
      target.append(reportPicture(caption, href, base));
    } else {
      const url = reportTarget(href, base);
      const node = document.createElement(url ? 'a' : 'span');
      if (url) node.href = url.href;
      if (title) node.title = title[1] ?? title[2];
      node.textContent = label;
      target.append(node);
    }
  }
  flush(text.length);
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
