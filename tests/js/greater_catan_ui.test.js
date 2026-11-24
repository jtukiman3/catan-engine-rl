// Greater Catan number-token UX helpers against a real engine view.
// Usage: node tests/js/greater_catan_ui.test.js view.json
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
const context = vm.createContext({view: {game}, selectedInventorHex: null,
  pretty: s => String(s).toLowerCase().replace(/_/g, " "), gainsMetropolis: () => false});
vm.runInContext(constant("labels") + ["numberMarker", "numberTokenEffect", "actionTitle", "actionLocation",
  "actionLocationLines", "phaseHint"].map(source).join("") +
  "Object.assign(globalThis,{numberMarker,numberTokenEffect,actionTitle,actionLocationLines,phaseHint,labels});", context);

const action = game.legal_actions[0];
assert.equal(action.type, "move_number_token");
assert.equal(context.labels.move_number_token, "Move a home number token");
assert.equal(context.actionTitle(action), `Move the ${action.number} to the new island`);
const lines = context.actionLocationLines(action);
assert.equal(lines.length, 2);
assert.match(lines[0], new RegExp(`^From the home island: .* ${action.number}$`));
assert.match(lines[1], /^To the new island: [a-z]+$/);
assert.match(context.phaseHint("choose_number_token"), /token supply is empty/);
assert.match(context.numberTokenEffect(game), /loses this token/);
assert.match(context.numberTokenEffect({greater_catan: {rules_relaxed: 2}}), /rules 1–2 are relaxed/);
assert.match(context.numberTokenEffect({greater_catan: {rules_relaxed: 1}}), /rule 1 \(no adjacent 6\/8/);

const state = game.greater_catan;
assert.ok(state.unnumbered_new_hexes.length && state.pending_hexes.length);
assert.equal(context.numberMarker(state.unnumbered_new_hexes[0], game).text, "?");
assert.equal(context.numberMarker(action.hex, game), null);
const depleted = {...game, greater_catan: {...state, depleted_home_hexes: [action.hex]}};
assert.equal(context.numberMarker(action.hex, depleted).kind, "depleted-number");
assert.equal(context.numberMarker(action.hex, {}), null);
console.log("greater catan ui ok");
