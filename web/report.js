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

// Treat links as indivisible tokens so emphasis can span one without
// rewriting its label or address. Limit unmatched opening brackets per token.
function reportInline(parent, text, base) {
  const tokens = /(!?)\[([^\[\]]*(?:\[[^\[\]]*)?)\]\(((?:[^()]|\([^()]*\))*)\)|https?:\/\/\S+|\*\*|__/gi;
  let cursor = 0;
  let delimiter = '';
  const pending = document.createDocumentFragment();

  function append(node) {
    (delimiter ? pending : parent).append(node);
  }
  function closeBold() {
    const strong = document.createElement('strong');
    strong.append(pending);
    parent.append(strong);
    delimiter = '';
  }

  for (const match of text.matchAll(tokens)) {
    const [raw, image, label, href] = match;
    const before = text.slice(cursor, match.index);
    if (before && (!image || before.trim() || parent.lastElementChild?.localName !== 'figure')) {
      append(before);
    }
    cursor = match.index + raw.length;
    if (image) {
      append(reportPicture(label, href, base));
    } else if (href !== undefined) {
      const target = reportTarget(href, base);
      const node = document.createElement(target ? 'a' : 'span');
      if (target) node.href = target.href;
      node.textContent = label;
      append(node);
    } else if (raw.length > 2) {
      // With **Source: https://example.org** the closing marker touches the URL.
      if (delimiter && raw.endsWith(delimiter)) {
        append(raw.slice(0, -2));
        closeBold();
      } else append(raw);
    } else {
      const left = text[match.index - 1] || '';
      const right = text[cursor] || '';
      if (delimiter === raw && /\S/.test(left) && !/[\p{L}\p{N}_]/u.test(right)
          && !(right === '.' && /\w/.test(text[cursor + 1] || ''))) {
        closeBold();
      } else if (delimiter === raw) {
        // A literal pair such as __init__.py must not capture later bold text.
        parent.append(delimiter, pending, raw);
        delimiter = '';
      } else if (!delimiter && !/[\p{L}\p{N}_]/u.test(left) && /\S/.test(right)) {
        delimiter = raw;
      } else append(raw);
    }
  }
  if (delimiter) parent.append(delimiter, pending);
  if (cursor < text.length) parent.append(text.slice(cursor));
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
      if (type === 'ol') li.value = Number(item[1].slice(0, -1));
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
