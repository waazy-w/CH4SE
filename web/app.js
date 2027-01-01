const $ = selector => document.querySelector(selector);
const labels = { leaking: 'Leaking', clear: 'Clear', unclear: 'Unclear' };
const dateLabel = date => new Date(date).toLocaleDateString('en-GB', {
  dateStyle: 'long', timeZone: 'UTC'
});
let map;
let frame = 0;

function worldView() {
  return { center: [8, 22], zoom: Math.max(0, Math.log2($('#map').clientWidth / 512)) };
}

function zoomTo(name, bounds) {
  if (!map) {
    $('#area').textContent = 'Map unavailable. Try again when the map has loaded.';
    return;
  }
  const options = { duration: matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 950 };
  if (bounds.length === 2) {
    map.easeTo({ ...options, center: bounds, zoom: 10 });
  } else {
    map.fitBounds(bounds, { ...options, padding: 38, maxZoom: 12, linear: true });
  }
  $('#reset').hidden = false;
  $('#area').textContent = 'Viewing ' + name;
}

$('#reset').onclick = () => {
  map.easeTo({ ...worldView(), duration: 550 });
  $('#query').value = '';
  $('#area').textContent = '';
  $('#reset').hidden = true;
};

// Keep OpenFreeMap's vector features, fonts, sprites and attribution.
// The style also provides Natural Earth shaded relief for regional views.
function charcoalTerrain(_, style) {
  for (const layer of style.layers) {
    const paint = layer.paint ||= {};
    if (layer.type === 'background') paint['background-color'] = '#19191a';
    if (layer.id === 'water') paint['fill-color'] = '#080809';
    if (layer.id.startsWith('landcover_')) paint['fill-color'] = '#232325';
    if (layer.id.startsWith('boundary_')) {
      paint['line-color'] = layer.id === 'boundary_state' ? '#58585c' : '#69696d';
      paint['line-opacity'] = layer.id === 'boundary_state'
        ? ['interpolate', ['linear'], ['zoom'], 2, 0, 6, 0.6] : 0.78;
      paint['line-blur'] = 0.15;
    }
    if (layer.type === 'symbol' && layer.layout?.['text-field']) {
      paint['text-color'] = layer.id.startsWith('place_country') ? '#cacacc' : '#a2a2a6';
      paint['text-halo-color'] = '#101010';
      paint['text-halo-width'] = 1.3;
    }
  }
  const water = style.layers.findIndex(layer => layer.id === 'water');
  if (water > 0 && style.sources.ne2_shaded) {
    style.layers.splice(water, 0, {
      id: 'terrain-relief', type: 'raster', source: 'ne2_shaded',
      paint: {
        'raster-saturation': -1,
        'raster-contrast': 0.6,
        'raster-brightness-max': 0.64,
        'raster-opacity': ['interpolate', ['linear'], ['zoom'], 0, 0.13, 6, 0.2, 9, 0]
      }
    });
  }
  return style;
}

function buildMap(sites) {
  if (!window.maplibregl) return;
  $('#offline').hidden = true;
  try {
    map = new maplibregl.Map({
      container: 'map',
      ...worldView(),
      renderWorldCopies: false, attributionControl: false
    });
    map.setStyle('https://tiles.openfreemap.org/styles/dark', { transformStyle: charcoalTerrain });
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
    map.on('movestart', event => {
      if (event.originalEvent) {
        $('#reset').hidden = false;
        $('#area').textContent = '';
      }
    });
    map.on('error', event => {
      if (!event.tile && !map.getStyle()?.layers?.length) $('#offline').hidden = false;
    });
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

let timer;
let playing = false;
function stop() {
  playing = false;
  clearTimeout(timer);
  $('#play').textContent = 'Play';
}

function measurements(check) {
  const empty = 'Not measured yet';
  const {confidence, tonnes_low: low, tonnes_high: high} = check;
  $('#confidence').textContent = Number.isFinite(confidence)
    ? confidence.toLocaleString('en', { style: 'percent', maximumFractionDigits: 2 }) : empty;
  $('#size').textContent = Number.isFinite(low) && Number.isFinite(high)
    ? low + '–' + high + ' tonnes/hour' : empty;
}

function openSite(site) {
  $('#place').textContent = site.name;
  const checks = [...site.checks].sort((a, b) => a.date.localeCompare(b.date));
  const picker = $('#day');
  picker.replaceChildren();
  for (const check of checks) picker.add(new Option(dateLabel(check.date), check.date));
  const sightings = checks.filter(check => check.status === 'leaking');
  picker.value = (sightings.at(-1) || checks.at(-1)).date;
  picker.disabled = checks.length === 1;
  $('#span').hidden = sightings.length < 2;
  if (sightings.length >= 2) {
    const days = (Date.parse(sightings.at(-1).date) - Date.parse(sightings[0].date)) / 86400000;
    const count = document.createElement('strong');
    count.textContent = days + (days === 1 ? ' day' : ' days');
    $('#span').replaceChildren(count, ' between first and last sightings');
  }

  const play = $('#play');
  play.hidden = checks.length < 2;
  const timeline = $('#timeline');
  timeline.replaceChildren();
  timeline.hidden = checks.length < 2;
  if (!timeline.hidden) checks.forEach((check, index) => {
    const button = document.createElement('button');
    button.dataset.state = check.status;
    button.title = dateLabel(check.date) + ' · ' + labels[check.status];
    button.setAttribute('aria-label', button.title);
    button.onclick = () => { stop(); render(index); };
    timeline.append(button);
  });

  async function render(index) {
    picker.selectedIndex = index;
    const check = checks[index];
    Array.from(timeline.children).forEach((button, i) =>
      button.setAttribute('aria-pressed', String(i === index)));
    $('#status').dataset.state = check.status;
    $('#status').textContent = labels[check.status] || 'Unknown';
    $('#review').textContent = check.checked_by_person ? 'Checked by a person' : 'Not checked yet';
    measurements(check);
    const loaded = showImages(check);
    const current = frame;
    await loaded;
    if (current !== frame || !playing) return;
    if (index === checks.length - 1) return stop();
    const next = checks[index + 1];
    for (const path of [next.photo, next.methane]) {
      if (path) new Image().src = '../data/' + path;
    }
    timer = setTimeout(() => render(index + 1), 1300);
  }
  picker.onchange = () => { stop(); render(picker.selectedIndex); };
  let resumeAt = 0;
  play.onclick = () => {
    if (playing) {
      resumeAt = picker.selectedIndex;
      stop();
      play.textContent = 'Resume';
      return;
    }
    const start = play.textContent === 'Resume' ? resumeAt : 0;
    playing = true;
    play.textContent = 'Pause';
    render(start);
  };
  render(picker.selectedIndex);
  $('#source').hidden = !/^https?:\/\//i.test(site.source_url);
  $('#source').href = site.source_url || '';
}

const normalize = text => text.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '');

function setupDirectory(sites) {
  const dialog = $('#directory');
  const filter = $('#filter');
  const list = $('#sightings');
  const order = new Intl.Collator('en', { sensitivity: 'base', numeric: true });
  const sorted = [...sites].sort((a, b) => order.compare(a.name, b.name));

  function refresh() {
    const terms = normalize(filter.value).split(/[\s,]+/).filter(Boolean);
    const matches = sorted.filter(site => terms.every(term => normalize(site.name).includes(term)));
    list.replaceChildren();
    for (const site of matches) {
      const link = document.createElement('a');
      link.href = '#' + encodeURIComponent(site.id);
      link.textContent = site.name;
      list.append(link);
    }
    $('#count').textContent = matches.length + (matches.length === 1 ? ' location' : ' locations');
    if (!matches.length) list.textContent = 'No sightings match your search.';
    list.scrollTop = 0;
  }

  $('#browse').onclick = () => {
    filter.value = '';
    refresh();
    dialog.showModal();
  };
  filter.oninput = refresh;
  filter.onkeydown = event => {
    if (event.key === 'Enter' && !event.isComposing) list.querySelector('a')?.click();
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      list.querySelector('a')?.focus();
    }
  };
  $('#dismiss').onclick = () => dialog.close();
  list.onclick = event => { if (event.target.closest('a')) dialog.close(); };
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
}

function setupSearch(sites) {
  const form = $('#search');
  const query = $('#query');
  const results = $('#results');
  // Natural Earth 1:10m: [name, description, bbox or city center, optional aliases].
  let places = [];
  let message = 'Loading places…';
  fetch('places.json').then(response => response.json()).then(rows => {
    places = rows.map(([name, type, bounds, aliases = '']) => ({
      name, type, bounds, key: normalize(name), aliases: normalize(aliases).split('|'),
      context: normalize(type)
    }));
    message = 'No matching places or sightings.';
  }).catch(() => {
    message = 'Place search unavailable. Try a tracked site.';
  }).finally(() => {
    if (document.activeElement === query && !results.hidden) update();
  });

  function addResult(name, type, select) {
    const button = document.createElement('button');
    button.type = 'button';
    const detail = document.createElement('small');
    detail.textContent = type;
    button.append(name, detail);
    button.onclick = () => {
      results.hidden = true;
      query.blur();
      query.value = '';
      select();
    };
    results.append(button);
  }

  function update() {
    const text = normalize(query.value.trim());
    const terms = text.split(/[\s,]+/).filter(Boolean);
    results.replaceChildren();
    const matches = [];
    for (const place of places) {
      if (!text && place.type !== 'Continent') continue;
      const exact = place.key === text || place.aliases.includes(text);
      const prefix = place.key.startsWith(text);
      if (!exact && !prefix && !terms.some(term => place.key.includes(term))) continue;
      if (!exact && !terms.every(term => place.key.includes(term) || place.context.includes(term))) continue;
      matches.push({ place, score: exact ? 0 : prefix ? 1 : 2 });
    }
    matches.sort((a, b) => a.score - b.score);
    const tracked = sites.filter(site => terms.every(term => normalize(site.name).includes(term)));
    function addSites() {
      for (const site of tracked) {
        addResult(site.name, 'Open sighting', () => { location.hash = encodeURIComponent(site.id); });
      }
    }
    const regionFirst = matches[0]?.score === 0 && !matches[0].place.type.startsWith('City ·');
    if (!regionFirst) addSites();
    for (const { place } of matches.slice(0, 8)) {
      addResult(place.name, place.type, () => zoomTo(place.name, place.bounds));
    }
    if (regionFirst) addSites();
    if (!results.childElementCount) results.textContent = message;
    results.hidden = false;
  }
  query.oninput = query.onfocus = query.onclick = update;
  form.onsubmit = event => {
    event.preventDefault();
    if (query.value.trim()) results.querySelector('button')?.click();
  };
  form.onkeydown = event => {
    if (event.key === 'Escape') {
      event.preventDefault();
      query.focus();
      results.hidden = true;
    } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (results.hidden) update();
      if (event.key === 'ArrowDown') {
        (event.target === query ? results.firstElementChild : event.target.nextElementSibling)?.focus();
      } else {
        (event.target.previousElementSibling || query).focus();
      }
    }
  };
  form.onfocusout = event => {
    if (!form.contains(event.relatedTarget)) results.hidden = true;
  };
  document.addEventListener('pointerdown', event => {
    if (!form.contains(event.target)) results.hidden = true;
  });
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
  setupSearch(sites);
  setupDirectory(sites);
  let previousView;
  let navigation = 0;
  const currentSite = () => sites.find(item => encodeURIComponent(item.id) === location.hash.slice(1));

  function route() {
    if ($('#directory').open) $('#directory').close();
    stop();
    frame++;
    const site = currentSite();
    loadReport(site);
    $('#home').hidden = !!site;
    $('article').hidden = $('#back').hidden = !site;
    document.title = 'CH₄SE · ' + (site?.name || 'Methane sightings');
    if (site) openSite(site);
    else if (map) {
      map.resize();
      if (previousView) map.jumpTo(previousView);
      previousView = null;
    }
    else buildMap(sites);
    window.scrollTo(0, 0);
  }
  window.onhashchange = async () => {
    const token = ++navigation;
    const site = currentSite();
    const motion = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    $('#results').hidden = true;
    $('#query').value = '';
    map?.stop();
    if (motion && site && map?.getStyle()?.layers?.length && !$('#home').hidden) {
      previousView ??= { center: map.getCenter(), zoom: map.getZoom() };
      // Start fetching the selected pair while the camera is moving.
      const ordered = [...site.checks].sort((a, b) => b.date.localeCompare(a.date));
      const check = ordered.find(item => item.status === 'leaking') || ordered[0];
      for (const path of [check.photo, check.methane]) {
        if (path) new Image().src = '../data/' + path;
      }
      $('#home').classList.add('approaching');
      await new Promise(resolve => {
        map.once('moveend', resolve);
        map.flyTo({
          center: [site.lon, site.lat],
          zoom: Math.min(map.getMaxZoom(), Math.max(6, map.getZoom() + 2)),
          duration: 1050, curve: 1.2
        });
      });
      if (token !== navigation) return;
    }
    $('#home').classList.remove('approaching');
    if (document.startViewTransition && motion) {
      document.startViewTransition(route);
    } else {
      route();
    }
  };
  $('#library').onload = () => { if (!map && !$('#home').hidden) buildMap(sites); };
  $('#library').onerror = () => { $('#offline').hidden = false; };
  window.addEventListener('load', () => {
    if (!window.maplibregl) $('#offline').hidden = false;
  });
  if (document.readyState === 'complete' && !window.maplibregl) $('#offline').hidden = false;
  route();
}
load().catch(() => {
  $('#message').hidden = false;
  $('#message').textContent = 'Couldn’t load satellite checks. Try reloading the page.';
});
