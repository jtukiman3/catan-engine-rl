/* Original 2D asset review surface, with the existing HD-2D study embedded.
   The sample positions are local and never create or join a game room. */
(() => {
  'use strict';
  const A = CatanArt, B = CatanBoard3D, $ = id => document.getElementById(id);
  const owners = [
    ['Coral', '#e9785c'], ['Azure', '#55a9d1'], ['Saffron', '#e5b74f'],
    ['Sage', '#83b488'], ['Violet', '#b08cdb'], ['Umber', '#d0b8a0'],
  ];
  const colors = owners.map(o => o[1]);
  const assets = [
    ['forest', 'Forest', 'terrain', 'Layered evergreen canopies, straight trunks, and warm timber. Look at the tree shapes and how much room they leave for roads.'],
    ['pasture', 'Pasture', 'terrain', 'Green grassland with three ivory sheep and small grass tufts. Look at the flock, the faces, and how the tile reads from a distance.'],
    ['fields', 'Fields', 'terrain', 'Golden wheat planted in regular rows. Compare the rhythm of the stalks and the contrast with saffron playing pieces.'],
    ['hills', 'Hills', 'terrain', 'Terracotta ridges and a row of cut clay blocks. Look at the hill silhouettes and the balance of clay against the red roofs.'],
    ['mountains', 'Mountains', 'terrain', 'Two angular slate peaks with pale snow caps. Look at their scale, the faces of the rock, and the pieces around them.'],
    ['desert', 'Desert', 'terrain', 'Two broad sand dunes and a lone cactus. Look at the relief, the color of the sand, and the robber’s silhouette.'],
    ['gold', 'Gold field', 'terrain', 'Bright gold crystal clusters on weathered rock, used in Seafarers. Look at the crystals and their contrast with the yellow terrain.'],
    ['sea', 'Open water', 'terrain', 'Turquoise hexes with short pale wave crests. Look at the seams, coastlines, and the ships against the water.'],
    ['hidden', 'Unexplored fog', 'terrain', 'The original cloud and question mark covering an undiscovered Seafarers tile. Compare its clarity with open water.'],
    ['settlement', 'Settlement', 'piece', 'Pale walls beneath an owner-colored pitched roof. Look at the doorway, roof trim, and how clearly you can tell who owns it.'],
    ['city', 'City', 'piece', 'A clustered building with a taller watchtower. Compare its silhouette with the settlement and the prominence of the player color.'],
    ['road', 'Road', 'piece', 'Owner-colored timber with a pale contrast rim and a brighter top edge. On the map, each segment fits the space around buildings and knights.'],
    ['ship', 'Ship', 'piece', 'Ivory sails, a wooden deck, and an owner-colored hull and pennant. Look at its scale along an edge and how the sail sits beside buildings.'],
    ['robber', 'Robber', 'piece', 'A dark cloaked traveler on a round base. Look at its silhouette against the desert and its distinction from player pieces.'],
    ['pirate', 'Pirate', 'piece', 'A slate hull and dark sail mark the sea blocker. Compare it with a player ship and judge whether the difference is immediate.'],
    ['knight', 'Knight', 'piece', 'A compact shield badge. The number shows strength; the pale or dark shield and small activity mark show whether it defends.'],
    ['wall', 'City wall', 'piece', 'Owner-colored walls and crenellations surround a city. Look at the outline and how clearly the wall remains visible beneath the building.'],
    ['metropolis', 'Metropolis', 'piece', 'The original city with a compact crown tucked into its roof silhouette. Compare its track marker with an ordinary city.'],
    ['merchant', 'Merchant', 'piece', 'A bag marker with an owner-colored rim. Look at its identity and its distinction from the robber.'],
    ...Object.entries(A.ports).map(([key, [name]]) => [key, name, 'port', 'Two timber piers connect the coastal corners to a painted canopy and cargo sign. Compare the resource symbols, colors, and trade ratios.']),
  ].map(([key, name, category, description], i) => ({key, name, category, description, index: i + 1}));
  const byKey = new Map(assets.map(a => [a.key, a]));
  const state = {view: '2d', mapView: '2d', backdrop: 'sea', selected: 'forest', category: 'terrain', owner: 0, strength: 1, active: true, numbers: false, pieces: true, harbors: true, ck: true, zoom: 1, pan: {x: 0, y: 0}};
  const modelCamera = {yaw: -.45, tilt: .65, zoom: 1};
  let game = null, normalLayout = null, drawPending = false, drag = null, modelDrag = null, selectedAnchor = null;
  let merchantOwner = 3;
  const radius = 52, stepY = Math.sqrt(3) * radius;
  const bag = '<path d="m30 9 8 4 13-4-5 17q22 22 9 30H25q-15-8 9-30Z" fill="#c59b63" stroke="#8e6843" stroke-width="2"/><path d="M29 27h23" stroke="#5f7d65" stroke-width="4"/><circle cx="40" cy="43" r="8" fill="#edce7d"/>';

  function samplePosition() {
    const l = {hexes: {}, vertices: {}, edges: {}, ports: [], view_box: {x: -360, y: -365, width: 720, height: 730}};
    const vertexKeys = new Map(), edgeKeys = new Map();
    const lands = [], seas = [];
    for (let q = -3; q <= 3; q++) for (let r = -3; r <= 3; r++) {
      const distance = Math.max(Math.abs(q), Math.abs(r), Math.abs(q + r));
      if (distance > 3) continue;
      const id = `h${q}_${r}`, x = radius * 1.5 * q, y = stepY * (r + q / 2), vertices = [];
      for (let i = 0; i < 6; i++) {
        const vx = x + radius * Math.cos(i * Math.PI / 3), vy = y + radius * Math.sin(i * Math.PI / 3);
        const key = `${vx.toFixed(3)},${vy.toFixed(3)}`;
        if (!vertexKeys.has(key)) {
          const v = `v${vertexKeys.size}`;
          vertexKeys.set(key, v); l.vertices[v] = {x: vx, y: vy};
        }
        vertices.push(vertexKeys.get(key));
      }
      l.hexes[id] = {x, y, vertices, terrain: 'sea', number: null};
      for (let i = 0; i < 6; i++) {
        const a = vertices[i], b = vertices[(i + 1) % 6], key = [a, b].sort().join(':');
        if (!edgeKeys.has(key)) {
          const e = `e${edgeKeys.size}`; edgeKeys.set(key, e); l.edges[e] = {a, b, hexes: []};
        }
        l.edges[edgeKeys.get(key)].hexes.push(id);
      }
      (distance <= 2 ? lands : seas).push(id);
    }
    lands.sort((a, b) => l.hexes[a].y - l.hexes[b].y || l.hexes[a].x - l.hexes[b].x);
    const terrain = ['forest', 'pasture', 'fields', 'mountains', 'hills', 'forest', 'fields', 'pasture', 'forest', 'desert', 'hills', 'pasture', 'mountains', 'fields', 'gold', 'hills', 'mountains', 'fields', 'forest'];
    const numbers = [10, 2, 9, 6, 4, 11, 8, 3, 5, null, 10, 12, 8, 4, 11, 6, 3, 5, 9];
    lands.forEach((id, i) => Object.assign(l.hexes[id], {terrain: terrain[i], number: numbers[i]}));
    // Keep the desert in the center of this visual sample.
    const center = 'h0_0', desert = lands.find(id => l.hexes[id].terrain === 'desert');
    [l.hexes[center].terrain, l.hexes[desert].terrain] = [l.hexes[desert].terrain, l.hexes[center].terrain];
    [l.hexes[center].number, l.hexes[desert].number] = [l.hexes[desert].number, l.hexes[center].number];
    l.hexes['h0_-3'].terrain = 'hidden';
    const coast = Object.entries(l.edges).filter(([, e]) => e.hexes.some(h => l.hexes[h].terrain === 'sea') && e.hexes.some(h => !['sea', 'hidden'].includes(l.hexes[h].terrain)));
    coast.sort(([, a], [, b]) => {
      const angle = e => Math.atan2((l.vertices[e.a].y + l.vertices[e.b].y) / 2, (l.vertices[e.a].x + l.vertices[e.b].x) / 2);
      return angle(a) - angle(b);
    });
    const cargo = [null, 'LUMBER', 'WOOL', 'GRAIN', null, 'ORE', 'BRICK', null, null];
    cargo.forEach((resource, i) => {
      const [, e] = coast[Math.floor(i * coast.length / cargo.length)];
      l.ports.push({vertices: [e.a, e.b], resource, ratio: resource ? 2 : 3});
    });
    const buildings = {}, knights = {}, routes = {}, occupied = [];
    const landVertices = [...new Set(lands.flatMap(id => l.hexes[id].vertices))];
    function vertex(x, y) {
      const candidates = landVertices.filter(id => occupied.every(other => Math.hypot(l.vertices[id].x - l.vertices[other].x, l.vertices[id].y - l.vertices[other].y) >= 56));
      candidates.sort((a, b) => Math.hypot(l.vertices[a].x - x, l.vertices[a].y - y) - Math.hypot(l.vertices[b].x - x, l.vertices[b].y - y));
      const id = candidates[0]; occupied.push(id); return id;
    }
    [[-145, -100, 'SETTLEMENT', 0], [135, -110, 'CITY', 1], [-170, 55, 'CITY', 2], [150, 65, 'METROPOLIS', 3], [-70, 150, 'SETTLEMENT', 1], [80, 150, 'SETTLEMENT', 0]].forEach(([x, y, kind, owner]) => buildings[vertex(x, y)] = {kind, owner});
    [[-50, -150, 1, true, 0], [65, -130, 1, false, 1], [-80, 0, 2, true, 2], [65, 0, 2, false, 3], [-160, 135, 3, false, 0], [30, 200, 3, true, 2]].forEach(([x, y, strength, active, owner]) => knights[vertex(x, y)] = {level: ['BASIC', 'STRONG', 'MIGHTY'][strength - 1], active, owner});
    for (const [v, piece] of Object.entries(buildings)) {
      const edges = Object.entries(l.edges).filter(([, e]) => (e.a === v || e.b === v) && e.hexes.every(h => !['sea', 'hidden'].includes(l.hexes[h].terrain)));
      for (const [id] of edges.slice(0, 2)) if (!routes[id]) routes[id] = {kind: 'ROAD', owner: piece.owner};
    }
    const waterEdges = Object.entries(l.edges).filter(([, e]) => e.hexes.every(h => l.hexes[h].terrain === 'sea'));
    [0, 1, 2, 3].forEach((owner, i) => {const [id] = waterEdges[Math.floor((i + .5) * waterEdges.length / 4)]; routes[id] = {kind: 'SHIP', owner};});
    const walled = Object.keys(buildings).find(id => buildings[id].kind === 'CITY');
    const metropolis = Object.keys(buildings).find(id => buildings[id].kind === 'METROPOLIS');
    return {layout: l, buildings, knights, routes, walls: [walled], metropolis_tracks: {[metropolis]: 'SCIENCE'}, robber_hex: center, pirate_hex: 'h3_-1', merchant: {hex: lands.find(id => l.hexes[id].terrain === 'pasture'), owner: 3}};
  }
  const sample = samplePosition();

  function viewGame() {
    const g = structuredClone(sample);
    if (!state.numbers) for (const h of Object.values(g.layout.hexes)) h.number = null;
    if (!state.harbors) g.layout.ports = [];
    if (!state.pieces) {g.buildings = {}; g.routes = {}; g.robber_hex = null; g.pirate_hex = null;}
    if (!state.ck || !state.pieces) {g.knights = {}; g.walls = []; g.metropolis_tracks = {}; g.merchant = null; for (const b of Object.values(g.buildings)) if (b.kind === 'METROPOLIS') b.kind = 'CITY';}
    if (g.merchant) g.merchant.owner = merchantOwner;
    return g;
  }
  const pips = n => '•'.repeat(Math.max(0, 6 - Math.abs(7 - n)));
  const fog = '<path d="M-28 6Q-21-13-5-7Q3-24 18-11Q34-7 27 10Q15 20-2 14Q-20 22-28 6Z" fill="#d8e5e0" stroke="#607d83" stroke-width="2"/><text y="5" text-anchor="middle" fill="#47666d" style="font:900 21px Georgia">?</text>';

  function assetSvg(key, owner = state.owner) {
    const color = colors[owner];
    if (A.ports[key]) return A.harborSvg(key);
    if (key === 'knight') return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -7 64 66" role="img" aria-label="Knight">${A.knightBadge(color, state.active, state.strength)}</svg>`;
    if (key === 'hidden') return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-65 -65 130 115" role="img" aria-label="Unexplored fog"><polygon points="52,0 26,45 -26,45 -52,0 -26,-45 26,-45" fill="#789aa2"/>${fog}</svg>`;
    if (key === 'merchant') return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 96 85" role="img" aria-label="Merchant"><circle cx="40" cy="32" r="34" fill="#fff2d5" stroke="${color}" stroke-width="5"/>${bag}</svg>`;
    if (key === 'metropolis') return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-65 -65 130 115" role="img" aria-label="Metropolis">${A.paths(A.model('city', color))}<path d="M-17-44L-10-54L0-45L10-54L17-44V-37H-17Z" fill="#f2cd54" stroke="#6c5523" stroke-width="1.5"/><text y="-41" text-anchor="middle" fill="#4d4025" style="font:900 8px sans-serif">S</text></svg>`;
    return A.svg(key, color);
  }

  // Match the game's 2D scale, projections, tokens, seams, routes, and piers.
  // Artwork always comes from CatanArt, so later asset edits appear here too.
  function flatBoard() {
    const l = game.layout, parts = ['<defs><filter id="pieceShadow"><feDropShadow dx="0" dy="2" stdDeviation="1.5" flood-opacity=".38"/></filter></defs>', B.boardFrame(l).svg];
    for (const [id, h] of Object.entries(l.hexes)) {
      const points = B.polygonPoints(h, l).map(p => `${p.x},${p.y}`).join(' ');
      const scenery = h.terrain === 'hidden' ? `<g transform="translate(${h.x} ${h.y})">${fog}</g>` : A.boardTerrain(h, normalLayout).svg;
      parts.push(`<g data-asset="${h.terrain}"><polygon class="hex ${h.terrain}" points="${points}"/>${scenery}</g>`);
      if (h.number) parts.push(`<g class="number-token ${[6, 8].includes(h.number) ? 'hot' : ''}" transform="translate(${id === game.robber_hex ? -12 : 0} 0)"><circle class="number" cx="${h.x}" cy="${h.y}" r="16"/><text class="number-text" x="${h.x}" y="${h.y - 2}">${h.number}</text><text class="number-pips" x="${h.x}" y="${h.y + 10}">${pips(h.number)}</text></g>`);
    }
    parts.push(B.boardSurface(l).svg);
    for (const port of l.ports) {
      const p = B.portPosition(port, l), key = port.resource ? 'port_' + port.resource.toLowerCase() : 'port_any';
      const access = [p.a, p.b].map(v => {
        const distance = Math.hypot(p.x - v.x, p.y - v.y), sx = v.x + (p.x - v.x) / distance * 10, sy = v.y + (p.y - v.y) / distance * 10;
        const d = `M${sx} ${sy}L${p.x} ${p.y}`;
        return `<path d="${d}" fill="none" stroke="#fff1cc" stroke-width="12" stroke-linecap="round"/><path d="${d}" fill="none" stroke="#35434a" stroke-width="9" stroke-linecap="round"/><path d="${d}" fill="none" stroke="#bb9463" stroke-width="6"/><path d="${d}" fill="none" stroke="#f1d19b" stroke-width="6" stroke-dasharray="1 5"/>`;
      }).join('');
      parts.push(`<g data-asset="${key}">${access}<g transform="translate(${p.x} ${p.y}) scale(.85)">${A.harbor(port.resource, port.ratio)}</g></g>`);
    }
    for (const [id, piece] of Object.entries(game.routes)) {
      parts.push(`<g data-asset="${piece.kind.toLowerCase()}" data-route="${id}">${normalLayout.routes.get(id)?.svg || ''}</g>`);
    }
    const surface = B.boardSurface(l);
    for (const [id, v] of Object.entries(l.vertices)) {
      const piece = game.buildings[id], knight = game.knights[id];
      if (piece) {
        const kind = piece.kind.toLowerCase();
        parts.push(`<g data-asset="${kind}" class="building" transform="translate(${v.x} ${v.y})">${normalLayout.buildings.get(id).svg}</g>`);
      } else if (knight) parts.push(`<g class="knight-piece" data-asset="knight" transform="translate(${v.x} ${v.y})">${A.boardKnight(colors[knight.owner], knight.active, knight.level)}</g>`);
      else if (surface.landVertices.has(id)) parts.push(`<circle class="vertex" cx="${v.x}" cy="${v.y}" r="1.7"/>`);
    }
    for (const [id, kind] of [[game.robber_hex, 'robber'], [game.pirate_hex, 'pirate']]) {
      const h = l.hexes[id]; if (!h) continue;
      const x = h.x + (kind === 'robber' ? 20 : 0), y = h.y + 8;
      parts.push(`<g data-asset="${kind}" class="blocker-marker"><ellipse cx="${x}" cy="${y}" rx="14" ry="9" fill="#fff4d5" stroke="#a54735" stroke-width="2.5"/><g transform="translate(${x} ${y}) scale(.72)">${A.paths(A.model(kind))}</g><g transform="translate(${h.x} ${h.y + 27})"><rect x="-23" y="-7" width="46" height="14" rx="5"/><text text-anchor="middle" dominant-baseline="central">${kind.toUpperCase()}</text></g></g>`);
    }
    $('board').innerHTML = parts.join('');
  }

  function notice(message) {
    $('studyNotice').textContent = message; $('studyNotice').hidden = false;
    clearTimeout(notice.timer); notice.timer = setTimeout(() => $('studyNotice').hidden = true, 4000);
  }
  let hdWindow = null, hdReady = null;
  function syncHDControls() {
    const h = hdWindow?.hd2dStudy;if (!h) return;
    $('hdTilt').value = h.state.tilt; $('hdTiltValue').textContent = `${h.state.tilt}°`;
    document.querySelectorAll('button[data-hd-camera]').forEach(b => b.setAttribute('aria-pressed', b.dataset.hdCamera === h.state.camera));
  }
  function hdInput(id, value) {
    const input = hdWindow?.document.getElementById(id);if (!input) return;
    if (input.type === 'checkbox') input.checked = value;else input.value = value;
    input.dispatchEvent(new hdWindow.Event(input.type === 'range' ? 'input' : 'change', {bubbles:true}));
  }
  function loadHD() {
    if (hdReady) return hdReady;
    hdReady = new Promise((resolve, reject) => {
      const frame = $('hd2dFrame'), timer = setTimeout(() => reject(Error('HD-2D preview did not load')), 20000);
      frame.onload = () => {
        clearTimeout(timer);
        const win = frame.contentWindow;if (!win?.hd2dStudy) {reject(Error('HD-2D sample is unavailable on this server'));return;}
        hdWindow = win;
        const style = win.document.createElement('style');
        style.textContent = `html,body{margin:0;width:100%;height:100%;overflow:hidden}header,aside,.intro,.legend,#combinedTable,.scene-label,.canvas-hint{display:none!important}main,.world{display:block!important;width:100%;height:100%;max-width:none;margin:0}#viewport{position:fixed;inset:0;width:100%;height:100%;min-height:0;max-height:none}#inspect{bottom:53px}`;
        win.document.head.append(style);
        win.document.getElementById('scene').addEventListener('pointerup', syncHDControls);
        win.document.getElementById('scene').addEventListener('keydown', syncHDControls);
        syncHDControls();resolve(win);
      };
      frame.src = '/graphics/hd2d/index.html';
    });
    return hdReady;
  }
  function requestDraw() {
    if (drawPending) return;
    drawPending = true;
    requestAnimationFrame(() => {drawPending = false; draw();});
  }
  function draw() {
    if (!game) return;
    if (state.view === '2d') {
      const b = B.boardFrame(game.layout).bounds, width = b.width / (state.zoom * .91), height = b.height / (state.zoom * .91);
      $('board').setAttribute('viewBox', `${b.x + b.width / 2 - width / 2 - state.pan.x} ${b.y + b.height / 2 - height / 2 - state.pan.y} ${width} ${height}`);
    }
    if (state.view === 'asset') drawAssetModel();
    updateMarkers();
  }
  function refreshBoard() {
    game = viewGame(); normalLayout = A.boardLayout(game, colors);
    if (state.view === '2d') flatBoard();
    requestDraw();
  }
  function screen(p) {
    const m = $('board').getScreenCTM(), box = $('studyViewport').getBoundingClientRect();
    return m ? {x: m.a * p.x + m.c * p.y + m.e - box.left, y: m.b * p.x + m.d * p.y + m.f - box.top} : {x: 0, y: 0};
  }
  function sceneItems() {
    const l = game.layout, items = [];
    for (const [id, b] of Object.entries(game.buildings)) {
      items.push({key: b.kind.toLowerCase(), p: {...l.vertices[id], z: 22}, priority: 3, owner: b.owner});
      if (game.walls.includes(id)) items.push({key: 'wall', p: {...l.vertices[id], z: 10}, priority: 2, owner: b.owner});
    }
    for (const [id, k] of Object.entries(game.knights)) items.push({key: 'knight', p: {...l.vertices[id], z: 22}, priority: 3, knight: k});
    for (const [id, r] of Object.entries(game.routes)) {
      const e = l.edges[id], a = l.vertices[e.a], b = l.vertices[e.b];
      items.push({key: r.kind.toLowerCase(), p: {...(normalLayout.routes.get(id)?.center || {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2}), z: r.kind === 'SHIP' ? 22 : 10}, priority: 2, owner: r.owner});
    }
    for (const port of l.ports) items.push({key: port.resource ? 'port_' + port.resource.toLowerCase() : 'port_any', p: {...B.portPosition(port, l), z: 24}, priority: 2});
    for (const [id, key] of [[game.robber_hex, 'robber'], [game.pirate_hex, 'pirate']]) if (l.hexes[id]) items.push({key, p: {x: l.hexes[id].x + (key === 'robber' ? 18 : 0), y: l.hexes[id].y + 5, z: 22}, priority: 3});
    if (game.merchant) {const h = l.hexes[game.merchant.hex]; items.push({key: 'merchant', p: {x: h.x - 24, y: h.y + 20, z: 20}, priority: 3, owner: game.merchant.owner});}
    for (const h of Object.values(l.hexes)) items.push({key: h.terrain, p: {x: h.x, y: h.y, z: h.terrain === 'sea' ? 0 : 8}, priority: 1});
    return items;
  }
  function updateMarkers() {
    const matches = sceneItems().filter(item => item.key === state.selected);
    const selected = state.view !== '2d' ? null : matches.find(item => selectedAnchor && item.p.x === selectedAnchor.x && item.p.y === selectedAnchor.y) || matches[0];
    $('selectionRing').hidden = !selected;
    if (selected) {const p = screen(selected.p); $('selectionRing').style.left = `${p.x}px`; $('selectionRing').style.top = `${p.y}px`;}
    const merchant = game.merchant, h = merchant && game.layout.hexes[merchant.hex];
    $('merchantMarker').hidden = !h || state.view !== '2d';
    if (h && state.view === '2d') {
      const p = screen({x: h.x, y: h.y, z: 10});
      Object.assign($('merchantMarker').style, {left: `${p.x - 23}px`, top: `${p.y + 25}px`});
      $('merchantMarker').style.setProperty('--merchant-owner', colors[merchantOwner]);
    }
  }
  function pick(e) {
    const rect = $('studyViewport').getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
    const candidates = sceneItems().map(item => ({...item, distance: Math.hypot(screen(item.p).x - x, screen(item.p).y - y)}));
    const scale = Math.min(rect.width / $('board').viewBox.baseVal.width, rect.height / $('board').viewBox.baseVal.height);
    const item = candidates.filter(i => i.distance < (i.priority === 1 ? 48 * scale : Math.max(15, 24 * scale))).sort((a, b) => b.priority - a.priority || a.distance - b.distance)[0];
    if (item) {
      if (item.owner != null) state.owner = item.owner;
      if (item.knight) {state.active = item.knight.active; state.strength = A.knightStrength(item.knight.level); state.owner = item.knight.owner;}
      select(item.key, item.p);
    }
  }
  function cards() {
    const shown = assets.filter(a => a.category === state.category);
    $('collectionCount').textContent = `${assets.length} assets · ${shown.length} in view`;
    $('studyAssets').innerHTML = shown.map(a => `<button data-key="${a.key}" aria-pressed="${a.key === state.selected}"><span class="card-number">${String(a.index).padStart(2, '0')}</span>${assetSvg(a.key)}<strong>${a.name}</strong><small>${a.category === 'terrain' ? 'Landscape' : a.category === 'port' ? 'Coastal harbor' : ['knight', 'wall', 'metropolis', 'merchant'].includes(a.key) ? 'Cities & Knights' : 'Playing piece'}</small></button>`).join('');
    $('studyAssets').querySelectorAll('button').forEach(button => button.onclick = () => {select(button.dataset.key);if(state.view === 'hd2d')setView('asset');});
    document.querySelectorAll('button[data-category]').forEach(button => button.setAttribute('aria-pressed', button.dataset.category === state.category));
  }
  function inspector() {
    const a = byKey.get(state.selected);
    $('inspectorPreview').innerHTML = assetSvg(a.key);
    $('selectedName').textContent = a.name;
    $('selectedCategory').textContent = a.category === 'terrain' ? 'LANDSCAPE' : a.category === 'port' ? 'HARBOR' : 'PLAYING PIECE';
    $('assetIndex').textContent = `${String(a.index).padStart(2, '0')} / ${assets.length}`;
    $('selectedDescription').textContent = a.description;
    // Player colors apply to ownership pieces; terrain retains its real palette.
    $('ownerName').textContent = owners[state.owner][0];
    $('ownerControl').hidden = a.category !== 'piece' || ['robber', 'pirate'].includes(a.key);
    document.querySelectorAll('button[data-owner]').forEach(button => button.setAttribute('aria-pressed', +button.dataset.owner === state.owner));
    $('knightControl').hidden = a.key !== 'knight';
    $('knightActive').checked = state.active;
    document.querySelectorAll('button[data-strength]').forEach(button => button.setAttribute('aria-pressed', +button.dataset.strength === state.strength));
    $('assetStageName').textContent = a.name;
    $('assetStageCategory').textContent = `${String(a.index).padStart(2, '0')} / ${$('selectedCategory').textContent}`;
    const vectorOnly = a.category === 'port' || ['knight', 'hidden', 'merchant'].includes(a.key);
    $('assetVector').hidden = !vectorOnly; $('assetModel').hidden = vectorOnly;
    $('assetVector').innerHTML = assetSvg(a.key);
    $('assetStageNote').textContent = vectorOnly ? 'Original illustration · Change player color or knight state in the inspector' : 'Original model · Drag to turn it · Scroll to zoom';
    $('assetModel').setAttribute('aria-label', `${a.name} original model. Drag or use arrow keys to rotate, plus and minus to zoom.`);
    requestDraw();
  }
  function select(key, anchor = null) {
    if (!byKey.has(key)) return;
    state.selected = key; state.category = byKey.get(key).category;
    selectedAnchor = anchor;
    if (key === 'merchant') state.owner = merchantOwner;
    modelCamera.yaw = -.45; modelCamera.tilt = .65; modelCamera.zoom = 1;
    cards(); inspector();
  }
  function drawAssetModel() {
    const canvas = $('assetModel'); if (canvas.hidden) return;
    const rect = canvas.getBoundingClientRect(); if (!rect.width || !rect.height) return;
    const dpr = Math.min(devicePixelRatio || 1, 2); canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
    const scale = Math.min(rect.width, rect.height) * .0078 * modelCamera.zoom;
    ctx.translate(rect.width / 2, rect.height * .59); ctx.scale(scale, scale);
    ctx.fillStyle = '#294c3520'; ctx.beginPath(); ctx.ellipse(0, 7, 40, 12, 0, 0, Math.PI * 2); ctx.fill();
    const kind = state.selected === 'metropolis' ? 'city' : state.selected;
    for (const f of A.projected(A.model(kind, colors[state.owner]), modelCamera.yaw, modelCamera.tilt)) {
      ctx.beginPath(); f.v.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
      ctx.fillStyle = ctx.strokeStyle = f.c; ctx.lineWidth = .25; ctx.fill(); ctx.stroke();
    }
    if (state.selected === 'metropolis') {
      ctx.fillStyle = '#fff5d9'; ctx.strokeStyle = '#4a6768'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(-10, -49, 7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#234349'; ctx.font = 'bold 9px sans-serif'; ctx.textAlign = 'center'; ctx.fillText('S', -10, -46);
    }
  }
  function setView(mode) {
    state.view = mode;if (mode !== 'asset') state.mapView = mode;
    $('board').toggleAttribute('hidden', mode !== '2d'); $('assetStage').hidden = mode !== 'asset'; $('hd2dFrame').hidden = mode !== 'hd2d';
    $('studyViewport').dataset.view = mode;
    $('hdControls').hidden = mode !== 'hd2d'; $('backdropControl').hidden = mode === 'hd2d'; $('boardControls').hidden = mode !== '2d';
    document.querySelector('.study-inspector').hidden = mode === 'hd2d';
    $('backToMap').hidden = mode !== 'asset';
    $('frameIsland').textContent = mode === 'asset' ? 'Reset model' : 'Frame island';
    $('sceneName').textContent = {'2d':'01 / 2D', hd2d:'02 / HD-2D', asset:'ASSET CLOSE-UP'}[mode];
    $('liveLabel').textContent = mode === 'hd2d' ? '● PIXELS & LIGHT' : '● ORIGINAL COLLECTION';
    $('sceneHint').textContent = mode === 'asset' ? 'Select any asset from the collection below' : mode === 'hd2d' ? 'Click to inspect · Drag vertically to tilt · Scroll to zoom' : 'Click to inspect · Drag to pan · Scroll to zoom';
    $('viewDescription').textContent = mode === 'hd2d' ? 'The HD-2D direction, in the same review space. Compare its silhouettes and atmosphere with the original 2D collection.' : 'A quiet place to review the familiar artwork. Compare silhouettes, terrain detail, player colors, and how everything fits together.';
    document.querySelectorAll('button[data-view]').forEach(button => button.setAttribute('aria-pressed', button.dataset.view === state.mapView));
    $('studyLoading').hidden = mode !== 'hd2d';
    if (mode === 'hd2d') {
      loadHD().then(() => {if (state.view !== 'hd2d') return; hdInput('motion', $('hdMotion').checked); $('studyLoading').hidden = true; hdWindow.hd2dStudy.requestDraw();}).catch(error => {hdReady = null;if (state.view === 'hd2d') {setView('2d');notice(error.message);}});
    } else if (hdWindow) hdInput('motion', false);
    refreshBoard(); inspector();
  }
  function zoom(amount) {
    if (state.view === 'hd2d') {const h = hdWindow?.hd2dStudy;if (h) {h.state.zoom = Math.max(.7, Math.min(2.2, h.state.zoom * amount)); h.updateCamera(); h.requestDraw();}return;}
    if (state.view === 'asset') modelCamera.zoom = Math.max(.5, Math.min(2, modelCamera.zoom * amount));
    else state.zoom = Math.max(.6, Math.min(3, state.zoom * amount));
    requestDraw();
  }
  function reset() {if (state.view === 'hd2d') {hdWindow?.document.getElementById('reset').click();syncHDControls();return;}state.zoom = 1; state.pan = {x:0,y:0};Object.assign(modelCamera,{yaw:-.45,tilt:.65,zoom:1});requestDraw();}

  document.querySelectorAll('button[data-view]').forEach(button => button.onclick = () => setView(button.dataset.view));
  document.querySelectorAll('button[data-hd-light]').forEach(button => button.onclick = () => {hdWindow?.document.querySelector(`button[data-light="${button.dataset.hdLight}"]`).click();document.querySelectorAll('button[data-hd-light]').forEach(b => b.setAttribute('aria-pressed', b === button));});
  document.querySelectorAll('button[data-hd-camera]').forEach(button => button.onclick = () => {hdWindow?.document.querySelector(`button[data-camera="${button.dataset.hdCamera}"]`).click();syncHDControls();});
  $('hdTilt').oninput = () => {hdWindow?.hd2dStudy.setTilt($('hdTilt').value);syncHDControls();};
  $('hdDepth').oninput = () => hdInput('depth', $('hdDepth').value);
  for (const [parent,child] of [['hdNumbers','labels'],['hdCK','ck'],['hdBloom','bloom'],['hdMotion','motion']]) $(parent).onchange = () => hdInput(child, $(parent).checked);
  document.querySelectorAll('button[data-backdrop]').forEach(button => button.onclick = () => {state.backdrop = button.dataset.backdrop; $('studyViewport').dataset.backdrop = state.backdrop; document.querySelectorAll('button[data-backdrop]').forEach(b => b.setAttribute('aria-pressed', b === button));});
  document.querySelectorAll('button[data-category]').forEach(button => button.onclick = () => {state.category = button.dataset.category; cards();});
  for (const [id, key] of [['showNumbers', 'numbers'], ['showPieces', 'pieces'], ['showHarbors', 'harbors'], ['showCK', 'ck']]) $(id).onchange = () => {state[key] = $(id).checked; refreshBoard();};
  owners.forEach(([name, color], owner) => {
    const button = document.createElement('button'); button.dataset.owner = owner; button.style.setProperty('--swatch', A.pieceColor(color)); button.setAttribute('aria-label', name); button.title = name;
    button.onclick = () => {state.owner = owner; if (state.selected === 'merchant') merchantOwner = owner; cards(); inspector(); refreshBoard();}; $('ownerSwatches').append(button);
  });
  document.querySelectorAll('button[data-strength]').forEach(button => button.onclick = () => {state.strength = +button.dataset.strength; cards(); inspector();});
  $('knightActive').onchange = () => {state.active = $('knightActive').checked; cards(); inspector();};
  $('merchantMarker').innerHTML = `<svg viewBox="0 0 80 64" aria-hidden="true">${bag}</svg><span>Merchant</span>`;
  $('merchantMarker').onclick = () => select('merchant');
  $('openCloseup').onclick = () => {setView('asset'); $('studyViewport').scrollIntoView({block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});};
  $('backToMap').onclick = () => setView(state.mapView);
  $('frameIsland').onclick = reset; $('zoomIn').onclick = () => zoom(1.2); $('zoomOut').onclick = () => zoom(1 / 1.2);

  for (const element of [$('board')]) {
    element.addEventListener('pointerdown', e => {if (e.button !== 0) return; drag = {x: e.clientX, y: e.clientY, distance: 0}; element.setPointerCapture(e.pointerId);});
    element.addEventListener('pointermove', e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y, rect = $('studyViewport').getBoundingClientRect();
      const scale = Math.min(rect.width / $('board').viewBox.baseVal.width, rect.height / $('board').viewBox.baseVal.height);
      state.pan.x += dx / scale; state.pan.y += dy / scale;
      drag.distance += Math.hypot(dx, dy); drag.x = e.clientX; drag.y = e.clientY; requestDraw();
    });
    element.addEventListener('pointerup', e => {const click = drag && drag.distance < 5; drag = null; if (click) pick(e);});
    element.addEventListener('pointercancel', () => drag = null);
    element.addEventListener('wheel', e => {e.preventDefault(); zoom(Math.exp(-e.deltaY * .001));}, {passive: false});
    element.addEventListener('keydown', e => {
      if (['+', '=', '-'].includes(e.key)) {e.preventDefault(); zoom(e.key === '-' ? 1 / 1.15 : 1.15);}
      if (e.key === 'Home') {e.preventDefault(); reset();}
      if (e.key.startsWith('Arrow')) {e.preventDefault(); const delta = 24 / state.zoom; if (e.key === 'ArrowLeft') state.pan.x += delta; if (e.key === 'ArrowRight') state.pan.x -= delta; if (e.key === 'ArrowUp') state.pan.y += delta; if (e.key === 'ArrowDown') state.pan.y -= delta; requestDraw();}
    });
  }
  const model = $('assetModel');
  model.onpointerdown = e => {modelDrag = {x: e.clientX, y: e.clientY}; model.setPointerCapture(e.pointerId);};
  model.onpointermove = e => {if (!modelDrag) return; modelCamera.yaw += (e.clientX - modelDrag.x) * .01; modelCamera.tilt = Math.max(.15, Math.min(1.5, modelCamera.tilt + (e.clientY - modelDrag.y) * .008)); modelDrag = {x: e.clientX, y: e.clientY}; requestDraw();};
  model.onpointerup = model.onpointercancel = () => modelDrag = null;
  model.addEventListener('wheel', e => {e.preventDefault(); zoom(Math.exp(-e.deltaY * .001));}, {passive: false});
  model.onkeydown = e => {if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-'].includes(e.key)) return; e.preventDefault(); if (e.key === 'ArrowLeft') modelCamera.yaw -= .15; if (e.key === 'ArrowRight') modelCamera.yaw += .15; if (e.key === 'ArrowUp') modelCamera.tilt = Math.min(1.5, modelCamera.tilt + .1); if (e.key === 'ArrowDown') modelCamera.tilt = Math.max(.15, modelCamera.tilt - .1); if (['+', '=', '-'].includes(e.key)) zoom(e.key === '-' ? 1 / 1.15 : 1.15); requestDraw();};

  // Export a composed scene: original pixels, backdrop, and the merchant marker.
  // A temporary 2D source carries the game's styles into a standalone SVG image.
  $('saveView').onclick = async () => {
    if (state.view === 'hd2d') {hdWindow?.document.getElementById('export').click();return;}
    const button = $('saveView'); button.disabled = true;
    try {
      const rect = $('studyViewport').getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
      const canvas = document.createElement('canvas'); canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
      const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
      const palettes = {sea: ['#699d98', '#35656c'], paper: ['#f0ecd9', '#c7c8af'], night: ['#2b5158', '#102d37']};
      const palette = state.view === 'asset' ? ['#ecf0df', '#d4decb'] : palettes[state.backdrop];
      const gradient = ctx.createRadialGradient(rect.width / 2, rect.height * .4, 0, rect.width / 2, rect.height * .4, Math.max(rect.width, rect.height) * .7);
      gradient.addColorStop(0, palette[0]); gradient.addColorStop(1, palette[1]); ctx.fillStyle = gradient; ctx.fillRect(0, 0, rect.width, rect.height);
      async function paintSvg(svgText, x, y, width, height) {
        const url = URL.createObjectURL(new Blob([svgText], {type: 'image/svg+xml;charset=utf-8'}));
        try {const img = new Image(); img.src = url; await img.decode(); ctx.drawImage(img, x, y, width, height);} finally {URL.revokeObjectURL(url);}
      }
      if (state.view === '2d') {
        const clone = $('board').cloneNode(true), style = document.createElementNS('http://www.w3.org/2000/svg', 'style');
        style.textContent = [...document.styleSheets].flatMap(sheet => [...sheet.cssRules].map(rule => rule.cssText)).join('\n') + '\n:root{background:transparent!important}';
        clone.prepend(style); clone.removeAttribute('hidden'); clone.setAttribute('width', rect.width); clone.setAttribute('height', rect.height);
        await paintSvg(new XMLSerializer().serializeToString(clone), 0, 0, rect.width, rect.height);
      } else if (!$('assetModel').hidden) {
        drawAssetModel(); const box = $('assetModel').getBoundingClientRect(); ctx.drawImage($('assetModel'), box.left - rect.left, box.top - rect.top, box.width, box.height);
      } else {
        const size = Math.min(rect.width * .6, rect.height * .65); await paintSvg(assetSvg(state.selected), (rect.width - size) / 2, (rect.height - size) / 2, size, size);
      }
      if (state.view !== 'asset' && !$('merchantMarker').hidden) {
        const box = $('merchantMarker').getBoundingClientRect();
        await paintSvg(assetSvg('merchant'), box.left - rect.left + 10, box.top - rect.top, 26, 26);
        const x = box.left - rect.left + box.width / 2, y = box.top - rect.top + 26;
        ctx.fillStyle = '#fff2d5'; ctx.strokeStyle = colors[merchantOwner]; ctx.lineWidth = 1;
        ctx.fillRect(x - 23, y, 46, 11); ctx.strokeRect(x - 23, y, 46, 11);
        ctx.fillStyle = '#293b38'; ctx.font = 'bold 8px sans-serif'; ctx.textAlign = 'center'; ctx.fillText('Merchant', x, y + 8); ctx.textAlign = 'left';
      }
      ctx.fillStyle = state.view === 'asset' || state.backdrop === 'paper' ? '#52684d' : '#f7f4de';
      ctx.font = '10px sans-serif'; ctx.fillText('CATAN / ORIGINAL COLLECTION', 25, 30);
      ctx.font = '12px Georgia'; ctx.fillText(state.view === 'asset' ? byKey.get(state.selected).name : `Original ${state.view.toUpperCase()} · Original collection`, 25, rect.height - 25);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('No image was produced');
      const url = URL.createObjectURL(blob), link = document.createElement('a'); link.href = url; link.download = `catan-original-${state.view === 'asset' ? state.selected : state.view}.png`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (error) {notice(`Could not save this view: ${error.message}`);} finally {button.disabled = false;}
  };
  new ResizeObserver(requestDraw).observe($('studyViewport'));
  new ResizeObserver(requestDraw).observe($('assetModel'));
  setView('2d'); cards(); inspector(); $('studyLoading').hidden = true;
  // Read-only inspection hooks for reproducible browser verification.
  window.originalStudy = {state, sample, assets, get game() {return game;}, get hdWindow() {return hdWindow;}, get normalLayout() {return normalLayout;}, screen, sceneItems};
})();
