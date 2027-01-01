// Reports use headings, paragraphs, standalone links and image pairs.
// Build the elements directly so the report never injects HTML.
function reportContent(markdown, url) {
  const content = document.createDocumentFragment();
  for (const line of markdown.split(/\r?\n/).map(text => text.trim()).filter(Boolean)) {
    const link = line.match(/^(!?)\[([^\]]+)\]\(([^)]+)\)$/);
    if (link) {
      const target = new URL(link[3], url);
      if (link[1]) {
        if (target.origin !== location.origin) continue;
        const image = new Image();
        image.alt = link[2];
        image.src = target.href;
        const figure = document.createElement('figure');
        const caption = document.createElement('figcaption');
        caption.textContent = link[2];
        image.onerror = () => {
          image.remove();
          caption.textContent += ' unavailable';
        };
        figure.append(image, caption);
        content.append(figure);
      } else if (['http:', 'https:'].includes(target.protocol)) {
        const anchor = document.createElement('a');
        anchor.href = target.href;
        anchor.textContent = link[2];
        content.append(anchor);
      }
    } else {
      const node = document.createElement(line.startsWith('# ') ? 'h2' : line.startsWith('## ') ? 'h3' : 'p');
      node.textContent = line.replace(/^#{1,2} /, '');
      content.append(node);
    }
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
