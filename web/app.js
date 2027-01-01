const select = selector => document.querySelector(selector);

function showImage(key, path, base) {
  const frame = select('#' + key);
  const missing = document.createElement('span');
  missing.textContent = 'Image unavailable';
  frame.replaceChildren(frame.querySelector('figcaption'), missing);
  if (!path) return;

  const image = new Image();
  image.alt = frame.querySelector('figcaption').textContent;
  image.onload = () => missing.replaceWith(image);
  image.src = base + path;
}

async function load() {
  let base = '../data/';
  let response = await fetch(base + 'leaks.json');
  // Only a missing file triggers the demo. Never replace empty results with a leak.
  if (response.status === 404) {
    base = 'sample/';
    response = await fetch(base + 'leaks.json');
    select('#sample').hidden = false;
    select('#note').textContent = 'Sample illustrations only. These are not satellite images.';
  }
  if (!response.ok) throw new Error(response.status);
  const sites = await response.json();
  const site = sites.find(item => item.checks?.length);
  if (!site) {
    select('#message').textContent = 'No satellite checks yet.';
    return;
  }
  select('h1').textContent = site.name;
  const checks = [...site.checks].sort((a, b) => b.date.localeCompare(a.date));
  const picker = select('#day');
  for (const check of checks) {
    const date = new Date(check.date).toLocaleDateString('en-GB', {
      dateStyle: 'long', timeZone: 'UTC'
    });
    picker.add(new Option(date, check.date));
  }
  picker.selectedIndex = Math.max(0, checks.findIndex(check => check.status === 'leaking'));
  picker.disabled = checks.length === 1;
  picker.addEventListener('change', renderDay);
  renderDay();

  function renderDay() {
    const check = checks[picker.selectedIndex];
    select('#status').dataset.state = check.status;
    select('#status').textContent = { leaking: 'Leaking', clear: 'Clear', unclear: 'Unclear' }[check.status] || 'Unknown';
    select('#review').textContent = check.checked_by_person ? 'Checked by a person' : 'Not checked yet';
    showImage('photo', check.photo, base);
    showImage('methane', check.methane, base);
  }

  if (/^https?:\/\//i.test(site.source_url)) {
    select('a').href = site.source_url;
    select('a').hidden = false;
  }
  select('#message').hidden = true;
  select('article').hidden = false;
}

load().catch(() => {
  select('#message').textContent = 'Couldn’t load satellite checks. Try reloading the page.';
});
