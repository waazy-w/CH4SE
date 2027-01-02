// NOAA's approximate solar position, evaluated in UTC so every viewer sees
// the same sun. https://gml.noaa.gov/grad/solcalc/solareqns.PDF
function sunPosition(now) {
  const year = now.getUTCFullYear();
  const start = Date.UTC(year, 0, 1);
  const minutes = (now - start) / 60000;
  const days = (Date.UTC(year + 1, 0, 1) - start) / 86400000;
  const angle = 2 * Math.PI * (minutes / 1440 - 0.5) / days;
  const { sin, cos } = Math;
  const correction = 229.18 * (0.000075 + 0.001868 * cos(angle) - 0.032077 * sin(angle)
    - 0.014615 * cos(2 * angle) - 0.040849 * sin(2 * angle));
  const lat = 0.006918 - 0.399912 * cos(angle) + 0.070257 * sin(angle)
    - 0.006758 * cos(2 * angle) + 0.000907 * sin(2 * angle)
    - 0.002697 * cos(3 * angle) + 0.00148 * sin(3 * angle);
  const lon = Math.PI * (1 - (minutes % 1440 + correction) / 720);
  return { lat, lon };
}

function installDaylight() {
  const globe = new Image();
  globe.fetchPriority = 'low';
  globe.src = 'blue-marble.jpg';
  // Project NASA's plate carrée image onto the same Mercator grid as the
  // night lights. MapLibre drapes both layers on its globe, including on pan.
  maplibregl.addProtocol('daylight', async ({ url }, { signal }) => {
    const [z, x, y] = url.slice('daylight://'.length).split('/').map(Number);
    const side = 2 ** z;
    const size = z === 0 ? 768 : 1024;
    const latitude = v => Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + v) / side)));
    signal.throwIfAborted();
    const tile = document.createElement('canvas');
    tile.width = tile.height = size;
    const ctx = tile.getContext('2d');
    const row = v => (0.5 - latitude(v) / Math.PI) * globe.height;
    const width = globe.width / side;
    for (let j = 0; j < size; j += 4) {
      const top = row(j / size);
      ctx.drawImage(globe, x * width, top, width, row((j + 4) / size) - top, 0, j, size, 4);
    }

    // Use a soft twilight band. A small, interpolated opacity mask keeps
    // the sunlight calculation cheap without blurring the satellite detail.
    const mask = document.createElement('canvas');
    const n = 128;
    mask.width = mask.height = n;
    const shade = mask.getContext('2d');
    const pixels = shade.createImageData(n, n);
    const sun = sunPosition(new Date());
    const hour = Array.from({length: n}, (_, i) =>
      Math.cos(2 * Math.PI * ((x + (i + 0.5) / n) / side - 0.5) - sun.lon));
    for (let j = 0; j < n; j++) {
      const lat = latitude((j + 0.5) / n);
      const a = Math.sin(lat) * Math.sin(sun.lat);
      const b = Math.cos(lat) * Math.cos(sun.lat);
      for (let i = 0; i < n; i++) {
        const elevation = a + b * hour[i]; // sine of the sun's altitude
        const t = Math.min(1, Math.max(0, (elevation + 0.12) / 0.32));
        const light = 0.64 + 0.36 * Math.sqrt(Math.max(0, elevation));
        pixels.data[4 * (j * n + i) + 3] = 255 * t * t * (3 - 2 * t) * light;
      }
    }
    shade.putImageData(pixels, 0, 0);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(mask, 0, 0, size, size);
    // Expired tiles are refreshed by MapLibre without resetting the camera.
    return { data: await createImageBitmap(tile), cacheControl: 'max-age=120' };
  });

  // Keep the night tiles independent of the day download. Both the local
  // and regional styles start with sunlight hidden and can arrive in any order.
  function showDaylight() {
    if (map.getLayer('sunlight') && map.getLayoutProperty('sunlight', 'visibility') === 'none') {
      map.setLayoutProperty('sunlight', 'visibility', 'visible');
    }
  }
  globe.decode().then(() => {
    if (!map) return;
    map.on('styledata', showDaylight);
    showDaylight();
  }, () => { /* The night layer still works without Blue Marble. */ });
}
