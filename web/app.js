const $ = selector => document.querySelector(selector);
const labels = { leaking: 'Leaking', no_leak_seen: 'No leak seen', unclear: 'Inconclusive', archive: 'Photo only' };
const statusLabel = status => labels[status] ?? 'Unknown';
const dateLabel = date => new Date(date).toLocaleDateString('en-GB', {
  dateStyle: 'long', timeZone: 'UTC'
});
let map;
let frame = 0;

function latestCheck(site) {
  return site.checks.reduce((last, check) => {
    if (check.date === last.date) return check.status === 'leaking' ? check : last;
    return check.date > last.date ? check : last;
  });
}

const utcDay = () => new Date().toISOString().slice(0, 10);
const resultLabel = status => status === 'leaking' ? 'Leak detected' : statusLabel(status);
const checkStamp = check => resultLabel(check.status) + ' · ' + dateLabel(check.date);
const dayMs = 86400000;
const dayNumber = date => Date.parse(date) / dayMs;
const dayString = number => new Date(number * dayMs).toISOString().slice(0, 10);
const shortDate = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeZone: 'UTC' });

// When a shortcut reaches its endpoint, keep the keyboard on the date control.
function setDateDisabled(button, disabled, dateControl) {
  if (disabled && document.activeElement === button) dateControl.focus();
  button.disabled = disabled;
}

function setupHistory(sites, today) {
  const checks = sites.flatMap(site => site.checks).sort((a, b) => a.date.localeCompare(b.date));
  const first = checks[0].date;
  const last = checks.at(-1).date;
  const detections = [...new Set(checks.filter(c => c.status === 'leaking').map(c => c.date))];
  const visible = new Map();
  const pins = new Map();
  const slider = $('#date-slider');
  const picker = $('#end-date');
  const all = $('#all-dates');
  const previous = $('#earlier-leak');
  const next = $('#later-leak');
  const scale = $('#date-scale');
  let active = '';

  picker.min = first;
  picker.max = today;
  slider.min = dayNumber(first);
  slider.max = dayNumber(today);
  // A range input always has a value. Use the last check as the initial
  // keyboard starting point, then keep the user's position across resets.
  slider.value = dayNumber(last);
  const length = Math.max(1, slider.max - slider.min);
  const position = date => (dayNumber(date) - slider.min) / length * 100 + '%';
  scale.replaceChildren();
  for (const check of checks) {
    const tick = document.createElement('i');
    tick.style.left = position(check.date);
    tick.dataset.state = check.status;
    scale.append(tick);
  }

  function updatePin(site, pin) {
    const check = visible.get(site);
    pin.hidden = !check;
    if (!check) return;
    if (check.status == null) delete pin.dataset.state;
    else pin.dataset.state = check.status;
    const stamp = checkStamp(check);
    pin.setAttribute('aria-label', site.name + ', ' + stamp);
    pin.querySelector('small').textContent = stamp;
  }

  function select(end) {
    active = end;
    // The selected day and the 29 preceding UTC dates, including month and year boundaries.
    const start = end && dayString(dayNumber(end) - 29);
    visible.clear();
    let hits = 0;
    let conclusive = false;
    for (const site of sites) {
      const rows = end ? site.checks.filter(c => c.date >= start && c.date <= end) : site.checks;
      if (!rows.length) continue;
      // An inconclusive revisit must not hide a detection inside the window.
      const leaks = end ? rows.filter(c => c.status === 'leaking') : [];
      const check = latestCheck({ checks: leaks.length ? leaks : rows });
      visible.set(site, check);
      if (check.status === 'leaking') hits++;
      if (rows.some(c => c.status === 'no_leak_seen')) conclusive = true;
    }
    pins.forEach((pin, site) => updatePin(site, pin));
    picker.value = end;
    if (end) slider.value = dayNumber(end);
    scale.style.setProperty('--start', end && start > first ? position(start) : '0%');
    scale.style.setProperty('--end', end ? position(end) : '100%');
    all.setAttribute('aria-pressed', String(!end));
    const before = end ? detections.findLast(date => date < end) : detections.at(-1);
    const after = end ? detections.find(date => date > end) : detections[0];
    previous.onclick = () => select(before);
    next.onclick = () => select(after);
    const count = visible.size;
    const period = end ? shortDate.format(Date.parse(start)) + ' – ' + shortDate.format(Date.parse(end)) : 'All dates';
    slider.setAttribute('aria-valuetext', period);
    setDateDisabled(previous, !before, slider);
    setDateDisabled(next, !after, slider);
    let summary = 'No checks in this window';
    if (hits) summary = 'Leak detected at ' + hits + (hits === 1 ? ' site' : ' sites');
    else if (count) summary = conclusive ? 'No detections' : 'No conclusive checks';
    $('#period-summary').textContent = end ? period + ' · ' + summary :
      (last < today ? 'No checks today · Last checked ' + dateLabel(last) : 'Latest check today (UTC)');
    $('#browse').disabled = !count;
    $('#directory-title').textContent = end ? period : 'Browse sites';
    $('#results').hidden = true;
  }

  $('#first-date').textContent = first.slice(0, 4);
  $('#first-date').onclick = () => select(first);
  $('#today').onclick = () => select(today);
  $('#jump-leak').hidden = !detections.length;
  slider.oninput = () => select(dayString(slider.valueAsNumber));
  // A tap on the same position may produce neither an input nor a click.
  slider.onpointerup = slider.onclick = () => { if (!active) slider.oninput(); };
  picker.onchange = () => {
    if (picker.validity.valid) select(picker.value);
  };
  picker.onblur = () => { if (!picker.validity.valid) picker.value = active; };
  all.onclick = () => select('');
  select('');
  return {
    visible,
    attach(site, pin) {
      pins.set(site, pin);
      updatePin(site, pin);
    },
    selected(site) { return active ? visible.get(site) : undefined; }
  };
}

function worldView() {
  const { clientWidth: width, clientHeight: height } = $('.map-frame');
  // Keep the whole globe in view as the two columns stack on smaller screens.
  const diameter = Math.max(1, Math.min(width, height));
  return { center: [16, 32], zoom: Math.log2(diameter / 184) };
}

function zoomTo(name, bounds) {
  if (!map) {
    $('#area').textContent = 'Map unavailable. Try again when the map has loaded.';
    return;
  }
  if (!$('#offline').hidden) return;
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
  map.easeTo({ ...worldView(), bearing: 0, pitch: 0, duration: 550 });
  $('#query').value = '';
  $('#area').textContent = '';
  $('#reset').hidden = true;
};

// Load the regional layers only as the global imagery starts to fade.
const regionalZoom = 3.6;
const roadColors = {
  highway_path: '#363f54', highway_minor: '#414c60',
  highway_major_casing: '#182033', highway_major_inner: '#67738a', highway_major_subtle: '#4c566e',
  highway_motorway_casing: '#1c2436', highway_motorway_inner: '#be9c71', highway_motorway_subtle: '#816d59'
};

function globeMap(_, style) {
  style.projection = { type: 'globe' };
  style.sky = {
    'sky-color': '#04070f', 'horizon-color': '#193f6c', 'sky-horizon-blend': 0.12,
    'atmosphere-blend': ['interpolate', ['linear'], ['zoom'], 0, 0.72, 4, 0.46, 6, 0]
  };
  for (const layer of style.layers) {
    if (layer.type !== 'background') layer.minzoom = Math.max(layer.minzoom || 0, regionalZoom);
    const paint = layer.paint ||= {};
    if (layer.type === 'background') paint['background-color'] = '#192335';
    if (layer.id === 'water') paint['fill-color'] = '#080f1e';
    if (layer.id === 'waterway') paint['line-color'] = '#080f1e';
    if (layer.id === 'landuse_residential') paint['fill-color'] = '#20283c';
    if (layer.id === 'building') paint['fill-color'] = '#2c374e';
    if (layer.id === 'landcover_wood' || layer.id === 'landuse_park') paint['fill-color'] = '#163539';
    if (layer.type === 'line' && roadColors[layer.id]) paint['line-color'] = roadColors[layer.id];
    if (layer.id.startsWith('boundary_')) {
      paint['line-color'] = layer.id === 'boundary_state' ? '#687788' : '#9aabbb';
      paint['line-opacity'] = layer.id === 'boundary_state'
        ? ['interpolate', ['linear'], ['zoom'], 4, 0, 6, 0.5]
        : ['interpolate', ['linear'], ['zoom'], 2, 0.07, 4, 0.4, 6, 0.7];
      paint['line-blur'] = 0.15;
    }
    if (layer.type === 'symbol' && layer.layout?.['text-field']) {
      paint['text-color'] = layer.id.startsWith('place_country') ? '#f2f4f8' : '#d6deeb';
      paint['text-halo-color'] = '#101010';
      paint['text-halo-width'] = 1.3;
    }
  }
  const water = style.layers.findIndex(layer => layer.id === 'water');
  if (water > 0 && style.sources.ne2_shaded) {
    style.layers.splice(water, 0, {
      id: 'terrain-relief', type: 'raster', source: 'ne2_shaded', minzoom: regionalZoom, maxzoom: 9,
      paint: {
        'raster-saturation': -1,
        'raster-contrast': 0.6,
        'raster-brightness-max': 0.64,
        'raster-opacity': ['interpolate', ['linear'], ['zoom'], 0, 0.13, 6, 0.2, 9, 0]
      }
    });
  }
  // Historical NASA imagery for context. Both layers fade into the regional map.
  style.sources.night = {
    type: 'raster', tileSize: 512, maxzoom: 2,
    tiles: [new URL('night/', document.baseURI).href + '{z}-{x}-{y}.webp']
  };
  if (typeof installDaylight === 'function') style.sources.daylight = {
    type: 'raster', tileSize: 512, maxzoom: 2,
    tiles: ['daylight://{z}/{x}/{y}']
  };
  const fade = ['interpolate', ['linear'], ['zoom'], regionalZoom, 1, 4, 0.86, 5, 0.25, 6, 0];
  const boundaries = style.layers.findIndex(layer => layer.id.startsWith('boundary_'));
  const position = boundaries < 0 ? 1 : boundaries;
  style.layers.splice(position, 0, {
    id: 'city-lights', type: 'raster', source: 'night', maxzoom: 6,
    paint: {
      'raster-opacity': fade,
      'raster-saturation': 0.13
    }
  });
  if (style.sources.daylight) style.layers.splice(position + 1, 0, {
    id: 'sunlight', type: 'raster', source: 'daylight', maxzoom: 6,
    layout: { visibility: 'none' },
    paint: {
      'raster-opacity': fade,
      'raster-saturation': -0.1
    }
  });
  return style;
}

function hasLocation({ lat, lon }) {
  return Number.isFinite(lat) && Math.abs(lat) <= 90 &&
    Number.isFinite(lon) && Math.abs(lon) <= 180;
}

async function loadRegionalMap() {
  // The local globe has its own layers even when the regional style fails.
  try {
    const response = await fetch('https://tiles.openfreemap.org/styles/dark', {
      signal: AbortSignal.timeout(10000)
    });
    if (!response.ok) throw new Error(response.status);
    const style = await response.json();
    if (!style?.layers?.length || !style.sources) throw new Error('Missing map layers');
    map.setStyle(style, { transformStyle: globeMap });
  } catch {
    $('#offline').hidden = false;
    // A search may have zoomed past the night imagery during the download.
    if (!$('#home').hidden && map.getZoom() >= regionalZoom) {
      map.jumpTo(worldView());
      $('#area').textContent = '';
      $('#reset').hidden = true;
    }
  }
}

// Draw over the page. Keep the camera and controls centered in the space beside the timeline.
function mapInsets() {
  const frame = $('.map-frame').getBoundingClientRect();
  const page = document.body.getBoundingClientRect();
  const insets = {
    left: frame.left, right: document.documentElement.clientWidth - frame.right,
    top: frame.top - page.top, bottom: page.bottom - frame.bottom
  };
  for (const [edge, value] of Object.entries(insets)) {
    $('#map').style.setProperty('--' + edge, value + 'px');
  }
  return insets;
}

// A label can cross the old column boundary. Only the page edges constrain it.
function positionPinLabel(pin) {
  const page = $('#map').getBoundingClientRect();
  const frame = $('.map-frame').getBoundingClientRect();
  const marker = pin.getBoundingClientRect();
  const label = pin.querySelector('span');
  const { width, height } = label.getBoundingClientRect();
  if (!width) return;
  const x = marker.left + marker.width / 2;
  const y = marker.top + marker.height / 2;
  let left = Math.max(page.left + 8, Math.min(x - width / 2, page.right - width - 8));
  // Leave room for the zoom buttons, credits and World view control.
  let top = frame.top, bottom = frame.bottom;
  for (const control of document.querySelectorAll('#map .maplibregl-ctrl, #reset, #area')) {
    const rect = control.getBoundingClientRect();
    if (!rect.width || rect.right <= left || rect.left >= left + width) continue;
    if (rect.top < frame.top + frame.height / 2) top = Math.max(top, rect.bottom);
    else bottom = Math.min(bottom, rect.top);
  }
  let above = y - top > bottom - y;
  // On short screens the zoom buttons and World view can leave too little
  // vertical space on both sides. Use the space left of the zoom buttons.
  const zoom = $('#map .maplibregl-ctrl-group')?.getBoundingClientRect();
  if (zoom && Math.max(y - top, bottom - y) < height + 28 && y - frame.top >= height + 36) {
    above = true;
    left = Math.max(page.left + 8, Math.min(left, zoom.left - width - 8));
  }
  const gap = Math.max(28, (above ? y - bottom : top - y) + 8);
  const stem = x - Math.max(left + 4, Math.min(x, left + width - 4));
  label.toggleAttribute('data-above', above);
  label.style.setProperty('--gap', gap + 'px');
  label.style.setProperty('--shift', left + width / 2 - x + 'px');
  label.style.setProperty('--angle', Math.atan2(above ? stem : -stem, gap) + 'rad');
}

function buildMap(sites, historyView) {
  if (!window.maplibregl) return;
  $('#offline').hidden = true;
  try {
    if (typeof installDaylight === 'function') installDaylight();
    const padding = mapInsets();
    map = new maplibregl.Map({
      container: 'map',
      ...worldView(),
      // Project pins on the globe even if the regional style never arrives.
      style: globeMap(null, {
        version: 8, sources: {}, layers: [{ id: 'background', type: 'background' }]
      }),
      minZoom: -1, renderWorldCopies: false, attributionControl: false
    });
    map.setPadding(padding);
    const layout = new ResizeObserver(() => {
      if ($('#home').hidden || matchMedia('print').matches) return;
      const insets = mapInsets();
      map.resize();
      map.setPadding(insets);
      if ($('#reset').hidden && !map.isMoving()) map.jumpTo(worldView());
    });
    layout.observe($('.map-frame'));
    layout.observe(document.body);
    // The load event waits for every visible tile. The first frame does not.
    map.once('render', () => {
      $('#map').classList.add('ready');
      loadRegionalMap();
    });
    // Keep the map credit visible even when the vector source is out of view.
    map.addControl(new maplibregl.AttributionControl({
      compact: false, customAttribution: '<a href="https://openfreemap.org" target="_blank">OpenFreeMap</a>'
    }));
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }));
    for (const site of sites) {
      if (!hasLocation(site)) continue;
      const pin = document.createElement('a');
      pin.href = '#' + encodeURIComponent(site.id);
      pin.className = 'pin';
      const tag = document.createElement('span');
      tag.textContent = site.name;
      tag.append(document.createElement('small'));
      tag.hidden = true;
      pin.append(tag);
      pin.onmouseenter = pin.onfocus = () => positionPinLabel(pin);
      historyView.attach(site, pin);
      new maplibregl.Marker({ element: pin, opacityWhenCovered: '0' })
        .setLngLat([site.lon, site.lat]).addTo(map);
    }
    map.on('render', () => {
      // Don't draw markers on top of the text when the globe pans underneath it.
      const heading = $('.heading').getBoundingClientRect();
      const header = $('header').getBoundingClientRect();
      const legend = $('.legend').getBoundingClientRect();
      for (const pin of document.querySelectorAll('.pin:not([hidden])')) {
        const rect = pin.getBoundingClientRect();
        const x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
        const obscured = y < header.bottom || y > legend.top || (x < heading.right && y < heading.bottom);
        pin.toggleAttribute('data-obscured', obscured);
        if (!obscured && pin.matches(':hover, :focus')) positionPinLabel(pin);
      }
    });
    // Scale the existing frame and its pins together. A canvas resize can
    // otherwise leave the printout one frame behind the marker positions.
    window.addEventListener('beforeprint', () => {
      if ($('#home').hidden) return;
      const globe = $('#map');
      const { clientWidth, clientHeight } = globe;
      globe.style.width = clientWidth + 'px';
      globe.style.height = clientHeight + 'px';
      const { left, right, top, bottom } = map.getPadding();
      const scale = Math.min(600 / (clientWidth - left - right), 380 / (clientHeight - top - bottom));
      globe.style.setProperty('--print-scale', scale);
    });
    window.addEventListener('afterprint', () => {
      const globe = $('#map');
      for (const property of ['width', 'height', '--print-scale']) globe.style.removeProperty(property);
    });
    map.on('movestart', event => {
      if (event.originalEvent) {
        $('#reset').hidden = false;
        $('#area').textContent = '';
      }
    });
    map.on('zoomend', () => {
      // MapLibre's zoom buttons can move the camera without a pointer event.
      if (Math.abs(map.getZoom() - worldView().zoom) > 0.02 && !$('#home').classList.contains('approaching')) {
        $('#reset').hidden = false;
      }
    });
    map.on('error', event => {
      if (!event.tile && !map.getStyle()?.layers?.length) $('#offline').hidden = false;
    });
  } catch {
    $('#offline').hidden = false;
  }
}

let preferredView = 'normal';
function selectView(view) {
  const active = $('#layers').lastElementChild;
  if (!active) return;
  for (const image of active.children) {
    image.hidden = image.dataset.view !== view;
  }
  $('#normal').setAttribute('aria-pressed', String(view === 'normal'));
  $('#infrared').setAttribute('aria-pressed', String(view === 'infrared'));
  $('#view-caption').textContent = view === 'infrared'
    ? 'Methane view from processed infrared data'
    : $('#infrared').disabled ? 'Satellite photo · No methane image available' : 'Natural-color satellite photo';
}
for (const view of ['normal', 'infrared']) {
  $('#' + view).onclick = () => {
    preferredView = view;
    selectView(view);
  };
}

const scene = $('#scene');
let zoom = 1;
let offsetX = 0;
let offsetY = 0;
function moveImages(x, y) {
  const limit = scene.clientWidth * (zoom - 1) / 2;
  offsetX = Math.max(-limit, Math.min(limit, x));
  offsetY = Math.max(-limit, Math.min(limit, y));
  scene.style.setProperty('--view', 'translate(' + offsetX + 'px,' + offsetY + 'px) scale(' + zoom + ')');
}
function setZoom(level) {
  const ratio = level / zoom;
  zoom = level;
  moveImages(offsetX * ratio, offsetY * ratio);
  scene.classList.toggle('zoomed', zoom > 1);
  $('#scale').textContent = zoom + '×';
  $('#minus').disabled = $('#scale').disabled = zoom === 1;
  $('#plus').disabled = zoom === 4;
  scene.tabIndex = zoom === 1 ? -1 : 0;
  scene.setAttribute('aria-label', zoom === 1 ? 'Satellite comparison' : 'Drag or use arrow keys to pan');
}
$('#minus').onclick = () => setZoom(zoom - 1);
$('#scale').onclick = () => setZoom(1);
$('#plus').onclick = () => setZoom(zoom + 1);
new ResizeObserver(() => moveImages(offsetX, offsetY)).observe(scene);

let drag;
scene.onpointerdown = event => {
  if (zoom === 1 || !event.isPrimary || event.button || event.target.closest('button')) return;
  event.preventDefault();
  scene.setPointerCapture(event.pointerId);
  drag = { x: event.clientX - offsetX, y: event.clientY - offsetY };
};
scene.onpointermove = event => {
  if (drag && scene.hasPointerCapture(event.pointerId)) moveImages(event.clientX - drag.x, event.clientY - drag.y);
};
scene.onlostpointercapture = () => { drag = null; };
scene.onkeydown = event => {
  if (event.target !== scene || zoom === 1) return;
  const delta = { ArrowLeft: [40,0], ArrowRight: [-40,0], ArrowUp: [0,40], ArrowDown: [0,-40] }[event.key];
  if (delta) {
    event.preventDefault();
    moveImages(offsetX + delta[0], offsetY + delta[1]);
  }
};

async function readImage(path, alt, base = '../data/') {
  if (!path) return null;
  const image = new Image();
  image.alt = alt;
  image.src = base + path;
  try {
    await image.decode();
    return image;
  } catch {
    return null;
  }
}

let preparedPair;
function loadPair(check) {
  return Promise.all([
    readImage(check.photo, 'Satellite photo', check.photoBase), readImage(check.methane, 'Methane view')
  ]);
}

async function showImages(check) {
  const request = ++frame;
  const layers = $('#layers');
  const old = layers.lastElementChild;
  if (old) {
    old.getAnimations().forEach(animation => animation.cancel());
    layers.replaceChildren(old);
  }
  $('#loading').hidden = false;
  scene.setAttribute('aria-busy', 'true');
  $('#normal').disabled = $('#infrared').disabled = true;
  $('#view-caption').textContent = '';
  const pairReady = preparedPair && preparedPair.check === (check.original || check) ? preparedPair.images : loadPair(check);
  preparedPair = null;
  const [photo, methane] = await pairReady;
  if (request !== frame) return;
  $('#loading').hidden = true;
  scene.setAttribute('aria-busy', 'false');
  $('#magnify').hidden = $('#control').hidden = !photo && !methane;
  if (!photo && !methane) {
    layers.textContent = 'Images unavailable';
    return;
  }

  const incoming = document.createElement('div');
  incoming.dataset.date = check.date;
  for (const image of [photo, methane].filter(Boolean)) {
    image.draggable = false;
    image.dataset.view = image === photo ? 'normal' : 'infrared';
    incoming.append(image);
  }
  if (!old) layers.replaceChildren();
  layers.append(incoming);
  $('#normal').disabled = !photo;
  $('#infrared').disabled = !methane;
  selectView(!photo ? 'infrared' : !methane ? 'normal' : preferredView);

  if (!old) return;
  if (old.dataset.date === check.date || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    old.remove();
    return;
  }
  old.setAttribute('aria-hidden', 'true');
  const direction = check.date > old.dataset.date ? 1 : -1;
  const timing = { duration: 370, easing: 'cubic-bezier(.25,.7,.25,1)' };
  old.animate([{ transform: 'translateX(0)' }, { transform: 'translateX(' + (-100 * direction) + '%)' }], timing)
    .onfinish = () => old.remove();
  incoming.animate([{ transform: 'translateX(' + (100 * direction) + '%)' }, { transform: 'translateX(0)' }], timing);
}

function measurements(check) {
  const empty = 'Not measured yet';
  const {confidence, tonnes_low: low, tonnes_high: high} = check;
  $('#confidence').textContent = Number.isFinite(confidence) && confidence >= 0 && confidence <= 1
    ? confidence.toLocaleString('en', { style: 'percent', maximumFractionDigits: 2 }) : empty;
  const measured = check.status === 'leaking' && Number.isFinite(low) && Number.isFinite(high)
    && low >= 0 && low < high;
  $('#size').textContent = measured ? low + '–' + high + ' tonnes per hour' : empty;
  const note = $('#size-note');
  const supplied = typeof check.size_note === 'string' ? check.size_note.trim() : '';
  const fallback = 'Dark ground can look like methane. The range does not cover that mistake. A person must check the image before this estimate is used.';
  note.textContent = check.status === 'leaking' ? supplied || (measured ? fallback : '') : '';
  note.hidden = !note.textContent;
  for (const field of [$('#size'), $('#confidence')]) field.classList.toggle('pending', field.textContent === empty);
}

function isDate(date) {
  return typeof date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(date) &&
    Number.isFinite(Date.parse(date)) && new Date(date).toISOString().slice(0, 10) === date;
}

// Archive dates have no detection status. Never include them in map markers,
// latest checks, or the count of days between actual methane sightings.
function timelineRows(site) {
  const captures = new Map();
  for (const capture of site.archive || []) {
    const date = capture?.date;
    if (!isDate(date)) continue;
    if (capture.time != null && (typeof capture.time !== 'string' ||
        !Number.isFinite(Date.parse(capture.time)))) continue;
    captures.set(date, capture);
  }

  // Only archive metadata is indexed by date. Two checks can share a day.
  const rows = site.checks.map(original => ({
    ...original, original, capture: captures.get(original.date)
  }));
  for (const check of site.checks) captures.delete(check.date);
  for (const [date, capture] of captures) {
    if (typeof capture.photo !== 'string' || !capture.photo.trim()) continue;
    rows.push({
      date, status: 'archive', photo: capture.photo, capture,
      photoBase: 'archive/' + encodeURIComponent(site.id) + '/'
    });
  }
  return rows.sort((a, b) => a.date.localeCompare(b.date));
}

// The image credit must name the year of every image. The page has it without
// a year, which stays true if no date can be read. Sentinel-2 started in 2015.
// The data file does not say which clean day a check was compared with.
// A damaged place must not stop the site, so anything that is not a list is skipped.
function showCredit(sites) {
  const list = value => Array.isArray(value) ? value : [];
  const dates = sites.flatMap(site => [
    ...list(site?.checks), ...timelineRows({ archive: list(site?.archive), checks: [] })
  ]).map(row => row?.date).filter(isDate);
  const years = [...new Set(dates.map(date => date.slice(0, 4)))].sort()
    .filter(year => year >= 2015 && year <= new Date().getUTCFullYear());
  $('.imagery-credit').textContent = ('Contains modified Copernicus Sentinel data ' +
    new Intl.ListFormat('en-GB').format(years)).trim();
}

function showWeather(capture) {
  $('#weather').hidden = $('#credit').hidden = !capture?.time;
  if (!capture?.time) return;
  $('#acquired').textContent = new Date(capture.time).toISOString().slice(11, 16) + ' UTC';
  const link = $('#scene-link');
  link.hidden = typeof capture.item !== 'string' || !capture.item.trim();
  if (link.hidden) link.removeAttribute('href');
  else link.href = 'https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a/items/' +
    encodeURIComponent(capture.item);
  const wind = capture.wind;
  const field = $('#wind');
  if (!wind || !Number.isFinite(wind.speed) || wind.speed < 0 || !Number.isFinite(wind.bearing)) {
    field.textContent = 'Unavailable';
    return;
  }
  const directions = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  const arrow = document.createElement('span');
  arrow.className = 'wind-arrow';
  arrow.setAttribute('aria-hidden', 'true');
  arrow.textContent = '↑';
  arrow.style.transform = 'rotate(' + wind.bearing + 'deg)';
  const towards = directions[(Math.round(wind.bearing / 45) % 8 + 8) % 8];
  if (wind.speed < 0.005) field.textContent = 'Calm';
  else field.replaceChildren(arrow, ' ' + wind.speed.toFixed(2) + ' m/s toward ' + towards);
}

function openSite(site, startAt) {
  preferredView = 'normal';
  setZoom(1);
  $('#meaning').open = false;
  $('#layers').replaceChildren();
  $('#place').textContent = site.name;
  $('#source').hidden = !/^https?:\/\//i.test(site.source_url);
  $('#source').href = site.source_url || '';
  return setupDates(site, startAt);
}

// Add late archive dates without resetting the selected check, zoom or image.
function setupDates(site, selected, keepImage = false) {
  const checks = timelineRows(site);
  const newest = latestCheck(site);
  const photosOnly = checks.filter(item => item.status === 'archive').length;
  $('#archive-summary').hidden = !photosOnly;
  $('#archive-summary').textContent = photosOnly + (photosOnly === 1 ? ' date' : ' dates') + ' without a methane check';
  const picker = $('#day');
  picker.replaceChildren();
  const dayLabels = checks.map((check, index) => {
    const date = check.date;
    const repeated = date === checks[index - 1]?.date || date === checks[index + 1]?.date;
    const label = dateLabel(date) + ' · ' + statusLabel(check.status);
    if (repeated) {
      const number = index - checks.findIndex(item => item.date === date) + 1;
      const name = label + ' (' + number + ')';
      picker.add(new Option(name, date + '-' + number));
      return name;
    }
    picker.add(new Option(dateLabel(date), date));
    return label;
  });
  const sightings = checks.filter(check => check.status === 'leaking');
  const initial = checks.find(row => selected && row.original === selected) ||
    sightings.at(-1) || checks.find(row => row.original === newest);
  picker.selectedIndex = checks.indexOf(initial);
  picker.disabled = checks.length === 1;
  $('#date-label').textContent = picker.disabled ? "Last checked" : "Viewing";
  $('#span').hidden = sightings.length < 2;
  if (sightings.length >= 2) {
    const days = dayNumber(sightings.at(-1).date) - dayNumber(sightings[0].date);
    const count = document.createElement('strong');
    count.textContent = days + (days === 1 ? ' day' : ' days');
    $('#span').replaceChildren(count, ' between first and last detections');
  }

  const previous = $('#previous');
  const next = $('#next');
  previous.hidden = next.hidden = picker.disabled;
  $('#date-label').hidden = !picker.disabled;
  const timeline = $('#timeline');
  const detection = sightings.at(-1);
  const latest = checks.find(row => row.original === newest);
  const lastSighting = $('#last-sighting');
  const lastCheck = $('#last-check');
  lastSighting.hidden = !detection || detection === latest;
  if (!lastSighting.hidden) {
    lastSighting.textContent = 'Last detection · ' + dateLabel(detection.date);
    lastSighting.onclick = () => render(checks.indexOf(detection));
  }
  lastCheck.textContent = 'Latest check · ' + dateLabel(newest.date) + ' · ' + resultLabel(newest.status);
  lastCheck.onclick = () => render(checks.indexOf(latest));
  $('#last').hidden = checks.length === 1;
  timeline.replaceChildren();
  timeline.hidden = checks.length < 2;
  if (!timeline.hidden) checks.forEach((check, index) => {
    const button = document.createElement('button');
    button.dataset.state = check.status;
    button.setAttribute('aria-label', dayLabels[index]);
    button.onmouseenter = button.onfocus = () => {
      const rect = button.getBoundingClientRect();
      button.style.setProperty('--tip', Math.min(innerWidth - 116, Math.max(116, rect.left + rect.width / 2)) - rect.left + 'px');
    };
    button.onclick = () => render(index);
    timeline.append(button);
  });

  function render(index, keepImage = false) {
    picker.selectedIndex = index;
    setDateDisabled(previous, index === 0, picker);
    setDateDisabled(next, index === checks.length - 1, picker);
    const check = checks[index];
    Array.from(timeline.children).forEach((button, i) =>
      button.setAttribute('aria-pressed', String(i === index)));
    $('#status').dataset.state = check.status;
    $('#status').textContent = statusLabel(check.status);
    const photoOnly = check.status === 'archive';
    $('#when').textContent = photoOnly ? 'Archive photo' :
      check.date === utcDay() ? 'Today (UTC)' : 'Past check';
    setDateDisabled(lastSighting, check === detection, picker);
    setDateDisabled(lastCheck, check === latest, picker);
    $('#estimates').hidden = $('#meaning').hidden = photoOnly;
    const review = check.checked_by_person ? 'Checked by a person' : 'Not checked yet';
    const cloudy = check.capture?.mostly_cloudy === true;
    $('#review').textContent = [photoOnly ? '' : review, cloudy ? 'Mostly cloudy' : ''].filter(Boolean).join(' · ');
    $('#review').hidden = photoOnly && !cloudy;
    showWeather(check.capture);
    measurements(check);
    if (!keepImage) showImages(check);
  }
  picker.onchange = () => render(picker.selectedIndex);
  previous.onclick = () => render(picker.selectedIndex - 1);
  next.onclick = () => render(picker.selectedIndex + 1);
  render(picker.selectedIndex, keepImage && initial.original === selected);
  return () => checks[picker.selectedIndex]?.original;
}

const normalize = text => text.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '');

function matchingSites(sites, visible, terms) {
  const named = sites.filter(site => {
    const name = normalize(site.name);
    return terms.every(term => name.includes(term));
  });
  const matches = named.filter(site => visible.has(site));
  return { matches, outsideDates: named.length > 0 && !matches.length };
}

const outsideDatesMessage = 'No checks for matching sites in this date range. Try All dates.';

function setupDirectory(sites, visible) {
  const dialog = $('#directory');
  const filter = $('#filter');
  const list = $('#sightings');
  const order = new Intl.Collator('en', { sensitivity: 'base', numeric: true });
  const sorted = [...sites].sort((a, b) => order.compare(a.name, b.name));

  function refresh() {
    const terms = normalize(filter.value).split(/[\s,]+/).filter(Boolean);
    const { matches, outsideDates } = matchingSites(sorted, visible, terms);
    list.replaceChildren();
    for (const site of matches) {
      const link = document.createElement('a');
      link.href = '#' + encodeURIComponent(site.id);
      const description = document.createElement('span');
      description.textContent = site.name;
      const stamp = document.createElement('small');
      stamp.textContent = checkStamp(visible.get(site));
      description.append(stamp);
      link.append(description);
      list.append(link);
    }
    $('#count').textContent = matches.length + (matches.length === 1 ? ' location' : ' locations');
    if (!matches.length) list.textContent = outsideDates ? outsideDatesMessage : 'No sites match your search.';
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

function setupSearch(sites, visible) {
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
    message = 'No matching places or sites.';
  }).catch(() => {
    message = 'Place search unavailable. Try a tracked site.';
  }).finally(() => {
    if (document.activeElement === query && !results.hidden) update();
  });

  function addResult(name, type, select) {
    const button = document.createElement('button');
    button.type = 'button';
    // Arrow keys move between suggestions. Tab leaves the search.
    button.tabIndex = -1;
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
    const { matches: tracked, outsideDates } = matchingSites(sites, visible, terms);
    function addSites() {
      for (const site of tracked) {
        addResult(site.name, 'View site · ' + checkStamp(visible.get(site)), () => { location.hash = encodeURIComponent(site.id); });
      }
    }
    const regionFirst = matches[0]?.score === 0 && !matches[0].place.type.startsWith('City ·');
    if (!regionFirst) addSites();
    for (const { place } of matches.slice(0, 8)) {
      addResult(place.name, place.type, () => zoomTo(place.name, place.bounds));
    }
    if (regionFirst) addSites();
    if (!results.childElementCount) results.textContent = outsideDates ? outsideDatesMessage : message;
    results.hidden = false;
  }
  query.oninput = query.onfocus = query.onclick = update;
  form.onsubmit = event => {
    event.preventDefault();
    if (query.value.trim()) results.querySelector('button')?.click();
  };
  form.onkeydown = event => {
    if (event.key === 'Tab') {
      results.hidden = true;
    } else if (event.key === 'Escape') {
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
  // Safari blurs the input before a result button receives its click.
  results.onmousedown = event => event.preventDefault();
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
  const today = utcDay();
  const sites = (await response.json()).filter(site => {
    if (typeof site?.id !== 'string' || !site.id || typeof site.name !== 'string' ||
        !Array.isArray(site.checks)) return false;
    site.checks = site.checks.filter(check => isDate(check?.date) && check.date <= today);
    return site.checks.length > 0;
  });
  if (!sites.length) {
    $('#message').textContent = 'No satellite checks yet.';
    return;
  }
  $('#message').hidden = true;
  showCredit(sites);
  const historyView = setupHistory(sites, today);
  setupSearch(sites, historyView.visible);
  setupDirectory(sites, historyView.visible);
  let previousView;
  let navigation = 0;
  const currentSite = () => sites.find(item => encodeURIComponent(item.id) === location.hash.slice(1));

  function archiveFor(site) {
    site.archiveRequest ??= fetch('archive/' + encodeURIComponent(site.id) + '/index.json', {
      signal: AbortSignal.timeout(5000)
    }).then(async response => {
      const rows = response.ok ? await response.json() : null;
      if (!Array.isArray(rows)) return;
      site.archive = rows;
      showCredit(sites);
    }).catch(() => {
      // The real checks remain usable. Reopening the site retries the archive.
    }).finally(() => { site.archiveRequest = null; });
    return site.archiveRequest;
  }

  function displaySite(site) {
    const version = navigation;
    const selected = openSite(site, historyView.selected(site));
    if (site.archive) return;
    const summary = $('#archive-summary');
    summary.hidden = false;
    summary.textContent = 'Loading more dates…';
    archiveFor(site).then(() => {
      if (version !== navigation || currentSite() !== site) return;
      if (site.archive?.length) setupDates(site, selected(), true);
      else summary.hidden = true;
    });
  }

  function route() {
    $('#home').classList.remove('approaching');
    if ($('#directory').open) $('#directory').close();
    frame++;
    const site = currentSite();
    $('#map-tools').hidden = $('#home').hidden = !!site;
    $('article').hidden = $('#back').hidden = !site;
    loadReport(site);
    document.title = 'CH₄SE · ' + (site?.name || 'Methane monitoring');
    window.scrollTo(0, 0);
    if (site) return displaySite(site);
    if (map) {
      map.resize();
      if (previousView) map.jumpTo($('#reset').hidden ? worldView() : previousView);
      previousView = null;
    }
    else buildMap(sites, historyView);
  }
  window.onhashchange = async () => {
    const token = ++navigation;
    const site = currentSite();
    const motion = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    $('#results').hidden = true;
    $('#query').value = '';
    map?.stop();
    if (motion && site && hasLocation(site) && map?.getStyle()?.layers?.length && !$('#home').hidden) {
      previousView ??= { center: map.getCenter(), zoom: map.getZoom() };
      // Start fetching the selected pair while the camera is moving.
      const ordered = [...site.checks].sort((a, b) => b.date.localeCompare(a.date));
      const check = historyView.selected(site) || ordered.find(item => item.status === 'leaking') || ordered[0];
      if (!site.archive) archiveFor(site);
      preparedPair = { check, images: loadPair(check) };
      $('#home').classList.add('approaching');
      await new Promise(resolve => {
        map.once('moveend', resolve);
        map.flyTo({
          center: [site.lon, site.lat],
          zoom: Math.min(map.getMaxZoom(), Math.max(6, map.getZoom() + 2)),
          duration: 720, curve: 1.2, easing: t => t * t * (3 - 2 * t)
        });
      });
      if (token !== navigation) return;
    }
    if (document.startViewTransition && motion && !document.hidden) {
      const transition = document.startViewTransition(route);
      // A second navigation can skip the animation before it starts.
      transition.ready.catch(error => {
        if (error.name !== 'AbortError' && error.name !== 'InvalidStateError') console.error(error);
      });
    } else {
      route();
    }
  };
  $('#library').onload = () => { if (!map && !$('#home').hidden) buildMap(sites, historyView); };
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
