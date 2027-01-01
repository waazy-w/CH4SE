const $ = selector => document.querySelector(selector);
const labels = { leaking: 'Leaking', clear: 'Clear', unclear: 'Unclear' };
const dateLabel = date => new Date(date).toLocaleDateString('en-GB', {
  dateStyle: 'long', timeZone: 'UTC'
});
let map;
let frame = 0;

function buildMap(sites) {
  if (!window.maplibregl) return;
  try {
    map = new maplibregl.Map({
      container: 'map', style: 'https://tiles.openfreemap.org/styles/dark',
      center: [8, 22], zoom: Math.max(0, Math.log2($('#map').clientWidth / 512)),
      renderWorldCopies: false, attributionControl: false
    });
    map.addControl(new maplibregl.AttributionControl({ compact: false }));
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }));
    for (const site of sites) {
      const pin = document.createElement('a');
      pin.href = '#' + encodeURIComponent(site.id);
      pin.className = 'pin';
      pin.setAttribute('aria-label', site.name);
      const tag = document.createElement('span');
      tag.textContent = site.name;
      tag.hidden = sites.length > 1;
      pin.append(tag);
      new maplibregl.Marker({ element: pin }).setLngLat([site.lon, site.lat]).addTo(map);
    }
    map.on('error', () => { if (!map.isStyleLoaded()) $('#offline').hidden = false; });
    map.on('load', () => $('#offline').hidden = true);
  } catch {
    $('#offline').hidden = false;
  }
}

function updateSplit() {
  const percent = Number($('#split').value);
  $('#scene').style.setProperty('--split', percent + '%');
  $('#split').setAttribute('aria-valuetext', percent + '% photo, ' + (100 - percent) + '% methane');
}
$('#split').oninput = updateSplit;
updateSplit();

async function readImage(path, alt) {
  if (!path) return null;
  const image = new Image();
  image.alt = alt;
  image.src = '../data/' + path;
  try {
    await image.decode();
    return image;
  } catch {
    return null;
  }
}

async function showImages(check) {
  const request = ++frame;
  $('#control').hidden = true;
  $('#layers').textContent = 'Loading images…';
  const [photo, methane] = await Promise.all([
    readImage(check.photo, 'Satellite photo'), readImage(check.methane, 'Methane view')
  ]);
  if (request !== frame) return;
  const pair = photo && methane;
  $('#layers').replaceChildren(...[photo, methane].filter(Boolean));
  if (!photo && !methane) $('#layers').textContent = 'Images unavailable';
  $('#left').textContent = photo ? 'Satellite photo' : 'Photo unavailable';
  $('#right').textContent = methane ? 'Methane view' : 'Methane view unavailable';
  $('#hint').hidden = $('#control').hidden = !pair;
}

function openSite(site) {
  $('#place').textContent = site.name;
  const checks = [...site.checks].sort((a, b) => a.date.localeCompare(b.date));
  const picker = $('#day');
  picker.replaceChildren();
  for (const check of checks) picker.add(new Option(dateLabel(check.date), check.date));
  const latest = checks.filter(check => check.status === 'leaking').pop() || checks.at(-1);
  picker.value = latest.date;
  picker.disabled = checks.length === 1;
  const render = () => {
    const check = checks[picker.selectedIndex];
    $('#status').dataset.state = check.status;
    $('#status').textContent = labels[check.status] || 'Unknown';
    $('#review').textContent = check.checked_by_person ? 'Checked by a person' : 'Not checked yet';
    showImages(check);
  };
  picker.onchange = render;
  render();
  $('#source').hidden = !/^https?:\/\//i.test(site.source_url);
  $('#source').href = site.source_url || '';
}

async function load() {
  const response = await fetch('../data/leaks.json');
  if (!response.ok) throw new Error(response.status);
  const sites = (await response.json()).filter(site => site.checks?.length);
  if (!sites.length) {
    $('#message').textContent = 'No satellite checks yet.';
    return;
  }
  $('#message').hidden = true;
  for (const site of sites) {
    const link = document.createElement('a');
    link.href = '#' + encodeURIComponent(site.id);
    link.textContent = site.name + ' →';
    $('#sites').append(link);
  }
  function route() {
    const site = sites.find(item => encodeURIComponent(item.id) === location.hash.slice(1));
    $('#home').hidden = !!site;
    $('article').hidden = $('#back').hidden = !site;
    document.title = 'CH₄SE · ' + (site?.name || 'Methane sightings');
    if (site) openSite(site);
    else if (map) map.resize();
    else buildMap(sites);
    window.scrollTo(0, 0);
  }
  window.onhashchange = route;
  $('#library').onload = () => { if (!map && !$('#home').hidden) buildMap(sites); };
  $('#offline').hidden = !!window.maplibregl;
  route();
}
load().catch(() => {
  $('#message').hidden = false;
  $('#message').textContent = 'Couldn’t load satellite checks. Try reloading the page.';
});
