// Longest-road highlight: the client path search must follow the engine's rules.
// Usage: node tests/js/seafarers_longest_route.test.js [engine-cases.json]
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const app = fs.readFileSync("src/catan_engine/seafarers_web/app.js", "utf8");
const start = app.indexOf("function longestRoutePath("), end = app.indexOf("let routeHighlight=", start);
assert.ok(start >= 0 && end > start, "longestRoutePath must stay a self-contained function");
const context = vm.createContext({});
vm.runInContext(app.slice(start, end) + "globalThis.longestRoutePath=longestRoutePath;", context);
const longest = context.longestRoutePath;

// pieces from compact specs: "ab:0R" = edge a-b owned by player 0 as a road (S = ship).
function board(specs, {buildings = {}, knights = {}} = {}) {
  const edges = {}, routes = {};
  for (const spec of specs) {
    const [ends, piece] = spec.split(":");
    edges[ends] = {a: ends[0], b: ends[1]};
    if (piece) routes[ends] = {owner: Number(piece[0]), kind: piece[1] === "S" ? "SHIP" : "ROAD"};
  }
  const owners = values => Object.fromEntries(Object.entries(values).map(([v, owner]) => [v, {owner}]));
  return {edges, routes, buildings: owners(buildings), knights: owners(knights)};
}

// Every returned trail must be a real, rule-abiding walk of the reported length.
function assertValidPath(pieces, pid, path) {
  assert.equal(path.edges.length, path.length);
  assert.equal(path.vertices.length, path.length ? path.length + 1 : 0);
  assert.equal(new Set(path.edges).size, path.edges.length, "each route at most once");
  const blocked = v => (pieces.buildings[v] && pieces.buildings[v].owner !== pid) || (pieces.knights[v] && pieces.knights[v].owner !== pid);
  path.edges.forEach((id, i) => {
    const edge = pieces.edges[id], route = pieces.routes[id], from = path.vertices[i], to = path.vertices[i + 1];
    assert.equal(route?.owner, pid, `edge ${id} must be owned by ${pid}`);
    assert.ok((edge.a === from && edge.b === to) || (edge.b === from && edge.a === to), `edge ${id} must join ${from}-${to}`);
    if (i > 0) {
      assert.ok(!blocked(from), `cannot continue through blocked vertex ${from}`);
      const previous = pieces.routes[path.edges[i - 1]];
      if (previous.kind !== route.kind) assert.equal(pieces.buildings[from]?.owner, pid, `road/ship switch at ${from} needs own building`);
    }
  });
}

// Independent exhaustive reference (no memo) for small random boards.
function bruteForce(pieces, pid) {
  const owned = Object.entries(pieces.routes).filter(([, r]) => r.owner === pid).map(([id, r]) => ({id, ...pieces.edges[id], kind: r.kind}));
  const blocked = v => (pieces.buildings[v] && pieces.buildings[v].owner !== pid) || (pieces.knights[v] && pieces.knights[v].owner !== pid);
  let best = 0;
  const visit = (v, used, previous, length) => {
    best = Math.max(best, length);
    if (length && blocked(v)) return;
    for (const e of owned) {
      if (used.has(e.id) || (e.a !== v && e.b !== v)) continue;
      if (previous && previous !== e.kind && pieces.buildings[v]?.owner !== pid) continue;
      used.add(e.id); visit(e.a === v ? e.b : e.a, used, e.kind, length + 1); used.delete(e.id);
    }
  };
  for (const v of new Set(owned.flatMap(e => [e.a, e.b]))) visit(v, new Set(), null, 0);
  return best;
}

function check(pieces, pid, expected, message) {
  const path = longest(pieces, pid);
  assert.equal(path.length, expected, message);
  assertValidPath(pieces, pid, path);
  assert.equal(path.length, bruteForce(pieces, pid), `${message} (reference)`);
  return path;
}

// Basics: empty, chain, branch and cycle.
check(board([]), 0, 0, "no routes");
check(board(["ab:1R"]), 0, 0, "only opponent routes");
check(board(["ab:0R", "bc:0R", "cd:0R"]), 0, 3, "simple chain");
check(board(["ab:0R", "bc:0R", "cd:0R", "ce:0R", "ef:0R"]), 0, 4, "branch: the longer arm wins, the other arm is a dead end");
check(board(["ab:0R", "bc:0R", "ca:0R", "cd:0R"]), 0, 4, "a trail may loop around a triangle and leave by the tail");
check(board(["ab:0R", "bc:0R", "cd:0R", "da:0R", "ae:0R"]), 0, 5, "square with a tail: e-a-b-c-d-a revisits a vertex, never an edge");
check(board(["ab:0R", "bc:0R", "cd:0R", "da:0R", "ae:0R", "cf:0R"]), 0, 5, "square with two tails cannot use all six edges");

// Opponent pieces cut through vertices; own pieces never do.
const line = ["ab:0R", "bc:0R", "cd:0R", "de:0R", "ef:0R"];
check(board(line, {buildings: {c: 1}}), 0, 3, "opponent settlement splits the road (c-d-e-f)");
check(board(line, {buildings: {c: 0}}), 0, 5, "own settlement does not block");
check(board(line, {knights: {d: 2}}), 0, 3, "opponent knight blocks like a building (a-b-c-d)");
check(board(line, {knights: {d: 0}}), 0, 5, "own knight does not block");
check(board(line, {buildings: {a: 1, f: 1}}), 0, 5, "a trail may start and end on opponent buildings");
check(board(line, {buildings: {b: 1, e: 2}}), 0, 3, "two blockers leave b-c-d-e");

// Roads and ships connect only through the owner's own building.
const mixed = ["ab:0R", "bc:0R", "cd:0R", "de:0S", "ef:0S", "fg:0S"];
check(board(mixed), 0, 3, "no road/ship switch without a building");
check(board(mixed, {buildings: {d: 0}}), 0, 6, "own settlement at the junction joins road and ship");
check(board(mixed, {knights: {d: 0}}), 0, 3, "an own knight is not a building for the switch");
check(board(mixed, {buildings: {d: 1}}), 0, 3, "an opponent building at the junction keeps road and ship apart");
check(board(mixed, {buildings: {d: 0, b: 1}}), 0, 5, "switch still works with a blocker elsewhere");
check(board(["ab:0S", "bc:0S", "cd:0R", "ce:0S"], {buildings: {c: 0}}), 0, 3, "same kind may continue past a junction without switching");

// The returned path is drawable: ordered vertices along real edges.
const drawn = check(board(["ab:0R", "bc:0R", "cd:0R", "be:0R"]), 0, 3, "fork");
assert.equal(drawn.vertices.length, 4);

// Random small boards against the independent reference, with 2 players' pieces.
let seed = 20261005;
const random = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const names = "abcdefghij";
for (let round = 0; round < 400; round++) {
  const specs = new Set(), buildings = {}, knights = {};
  const count = 4 + Math.floor(random() * 9);
  while (specs.size < count) {
    const a = names[Math.floor(random() * names.length)], b = names[Math.floor(random() * names.length)];
    if (a === b || [...specs].some(s => s.startsWith(a + b) || s.startsWith(b + a))) continue;
    specs.add(`${a}${b}:${random() < .72 ? 0 : 1}${random() < .3 ? "S" : "R"}`);
  }
  for (const v of names) {
    const r = random();
    if (r < .12) buildings[v] = 0; else if (r < .22) buildings[v] = 1; else if (r < .28) knights[v] = random() < .5 ? 0 : 1;
  }
  const pieces = board([...specs], {buildings, knights});
  for (const pid of [0, 1]) {
    const path = longest(pieces, pid);
    assertValidPath(pieces, pid, path);
    assert.equal(path.length, bruteForce(pieces, pid), JSON.stringify({specs: [...specs], buildings, knights, pid}));
  }
}

// Longest Road race indicator: how far the viewer is from taking or keeping the award.
const statusStart = app.indexOf("function longestRoadStatus("), statusEnd = app.indexOf("function roadStatusText(", statusStart);
assert.ok(statusStart >= 0 && statusEnd > statusStart, "longestRoadStatus must stay a self-contained function");
vm.runInContext(app.slice(statusStart, statusEnd) + "globalThis.longestRoadStatus=longestRoadStatus;", context);
const roadStatus = (lengths, holder, me = 0) => context.longestRoadStatus(lengths.map((n, id) => ({id, longest_route: n, has_longest_route: id === holder})), me);
const plain = value => JSON.parse(JSON.stringify(value));
assert.deepEqual(plain(roadStatus([3, 2, 4], null)), {mine: 3, bestOther: 4, holder: null, holderLength: null, state: "open", target: 5, need: 2, contested: false}, "nobody at 5 yet: the target is 5");
assert.deepEqual(plain(roadStatus([0, 0, 0], null)), {mine: 0, bestOther: 0, holder: null, holderLength: null, state: "open", target: 5, need: 5, contested: false});
assert.deepEqual(plain(roadStatus([4, 6, 6], null)), {mine: 4, bestOther: 6, holder: null, holderLength: null, state: "open", target: 7, need: 3, contested: true}, "a tie at 6 means nobody holds it; 7 takes it");
assert.deepEqual(plain(roadStatus([6, 6, 2], null)), {mine: 6, bestOther: 6, holder: null, holderLength: null, state: "open", target: 7, need: 1, contested: true}, "tied with another player: one more segment");
assert.deepEqual(plain(roadStatus([4, 7, 5], 1)), {mine: 4, bestOther: 7, holder: 1, holderLength: 7, state: "chase", target: 8, need: 4, contested: false}, "beat the holder by one");
assert.deepEqual(plain(roadStatus([6, 6, 3], 1)), {mine: 6, bestOther: 6, holder: 1, holderLength: 6, state: "chase", target: 7, need: 1, contested: false}, "a tie with the holder is not enough");
assert.deepEqual(plain(roadStatus([8, 6, 3], 0)), {mine: 8, bestOther: 6, holder: 0, holderLength: 8, state: "hold", lead: 2, tied: false}, "you hold it with a lead");
assert.deepEqual(plain(roadStatus([6, 6, 1], 0)), {mine: 6, bestOther: 6, holder: 0, holderLength: 6, state: "hold", lead: 0, tied: true}, "you keep it on a tie");
assert.equal(context.longestRoadStatus([{id: 0}, {id: 1, longest_route: 3}], 0), null, "no indicator without the engine's length");
assert.equal(context.longestRoadStatus([{id: 1, longest_route: 3}], 0), null, "no indicator for a spectator");

// Against the engine rule itself: _update_awards keeps the holder among the leaders
// (max length, at least 5) and otherwise awards it only to a single leader.
function updateAward(lengths, owner) {
  const maximum = Math.max(0, ...lengths), leaders = lengths.map((n, i) => n === maximum && n >= 5 ? i : -1).filter(i => i >= 0);
  return leaders.includes(owner) ? owner : leaders.length === 1 ? leaders[0] : null;
}
for (let round = 0; round < 3000; round++) {
  const players = 3 + Math.floor(random() * 4), lengths = Array(players).fill(0);
  let owner = null;
  for (let step = 0; step < 6 + Math.floor(random() * 30); step++) {
    const who = Math.floor(random() * players);
    lengths[who] = Math.max(0, lengths[who] + (random() < .82 ? 1 : -Math.floor(random() * 3)));
    owner = updateAward(lengths, owner);
  }
  const me = Math.floor(random() * players), status = roadStatus(lengths, owner, me);
  if (owner === me) {
    assert.equal(status.state, "hold"); assert.equal(status.lead, lengths[me] - Math.max(0, ...lengths.filter((_, i) => i !== me)));
    continue;
  }
  let gain = 0; // smallest number of extra segments that makes the viewer the holder
  while (updateAward(lengths.map((n, i) => i === me ? n + gain : n), owner) !== me) gain++;
  assert.equal(status.need, gain, JSON.stringify({lengths, owner, me, status}));
  assert.equal(status.target, lengths[me] + gain);
  assert.equal(status.state, owner === null ? "open" : "chase");
}
console.log("Longest Road indicator: open, contested, chase, hold and tie cases match the award rule");

// Optional engine cross-check: cases dumped from SeafarersGame._longest_route.
if (process.argv[2]) {
  const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  assert.ok(cases.length > 0);
  for (const item of cases) {
    const path = longest(item.pieces, item.player);
    assert.equal(path.length, item.expected, `${item.label}: player ${item.player}`);
    assertValidPath(item.pieces, item.player, path);
  }
  console.log(`Engine cross-check: ${cases.length} player positions match _longest_route`);
}
console.log("Longest-route path: blocking, road/ship switches, drawable trails and random boards passed");
