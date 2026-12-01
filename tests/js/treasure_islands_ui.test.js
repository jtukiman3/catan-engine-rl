// The Treasure Islands UI helpers against a real engine view (a grain/wool/brick treasure being chosen).
// Usage: node tests/js/treasure_islands_ui.test.js view.json
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const app = fs.readFileSync("src/catan_engine/seafarers_web/app.js", "utf8");
function source(name) {
  const start = app.indexOf(`function ${name}(`), end = app.indexOf("\nfunction ", start + 1);
  assert.ok(start >= 0 && end > start, `${name} must stay a self-contained function`);
  return app.slice(start, end) + "\n";
}
function constant(name) {
  const start = app.indexOf(`const ${name}=`), end = app.indexOf(";\n", start);
  assert.ok(start >= 0 && end > start, `${name} must stay a constant`);
  return app.slice(start, end + 2);
}

const game = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const context = vm.createContext({view: {game}, scenarioCatalog: [],
  pretty: s => String(s).toLowerCase().replace(/_/g, " ")});
vm.runInContext(constant("labels") + ["treasureChestMarkers", "treasureHint", "phaseHint", "scenariosForMode",
  "scenarioTarget", "typeLabel"].map(source).join("") +
  "Object.assign(globalThis,{treasureChestMarkers,treasureHint,phaseHint,scenariosForMode,scenarioTarget,typeLabel,labels});",
  context);

// Chests: one hidden marker per remaining chest; no treasure type is ever drawn.
const chests = game.treasure_islands.chests;
assert.equal(chests.length, 14);
const svg = context.treasureChestMarkers(game, game.layout.vertices);
assert.equal((svg.match(/class="treasure-chest"/g) || []).length, 14);
for (const id of chests) assert.ok(svg.includes(`data-chest="${id}"`));
for (const kind of ["grain_wool_brick", "any_1", "any_2", "free_routes", "development"]) assert.ok(!svg.includes(kind));
assert.equal(context.treasureChestMarkers({}, game.layout.vertices), "");

// The resolving treasure names itself in the status line; the choice uses the resource dialog.
assert.equal(game.phase, "choose_treasure");
assert.equal(context.treasureHint(game), "Treasure · 1 grain, wool or brick · choose one");
assert.equal(context.treasureHint({...game, treasure_islands: {...game.treasure_islands, resolving: null}}), null);
assert.match(context.phaseHint("choose_treasure"), /grain, wool or brick/);
assert.equal(context.labels.choose_treasure, "Choose treasure resource");
assert.deepEqual(game.legal_actions.map(a => a.resource), ["GRAIN", "WOOL", "BRICK"]);
context.view.game = {...game, legal_actions: [{type: "choose_gold", count: 2}],
  treasure_islands: {...game.treasure_islands, resolving: {kind: "any_2", label: "any 2 resources", player: 0}}};
assert.equal(context.typeLabel("choose_gold"), "Choose 2 treasure resources");
context.view.game = {...game, legal_actions: [{type: "choose_gold", count: 1}], treasure_islands: undefined};
assert.equal(context.typeLabel("choose_gold"), "Choose 1 gold resources");

// Lobby: per-player-count targets; Seafarers-only maps leave the combined mode.
const catalog = [{id: "base", target_score: 10}, {id: "fog-islands", target_score: 12},
  {id: "treasure-islands", target_score: 14, target_scores: {"3": 15, "4": 14}, seafarers_only: true}];
assert.equal(context.scenarioTarget(catalog[2], 3), 15);
assert.equal(context.scenarioTarget(catalog[2], "4"), 14);
assert.equal(context.scenarioTarget(catalog[1], 3), 12);
assert.deepEqual(context.scenariosForMode("seafarers", catalog).map(s => s.id), ["fog-islands", "treasure-islands"]);
assert.deepEqual(context.scenariosForMode("combined", catalog).map(s => s.id), ["fog-islands"]);
assert.deepEqual(context.scenariosForMode("base", catalog).map(s => s.id), ["base"]);
console.log("treasure islands ui ok");
