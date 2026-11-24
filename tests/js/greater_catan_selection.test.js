const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const app = fs.readFileSync('src/catan_engine/seafarers_web/app.js', 'utf8');
function source(name) {
  const start = app.indexOf(`function ${name}(`);
  const end = app.indexOf('\nfunction ', start + 1);
  assert.ok(start >= 0 && end > start);
  return app.slice(start, end) + '\n';
}
// The two destinations have identical terrain: a text-only list cannot tell them apart.
const moves = ['left', 'right'].map(destination_hex => ({
  type: 'move_number_token', hex: 'home', destination_hex, number: 6,
}));
let submitted = null, renders = 0;
const game = {phase: 'choose_number_token', legal_actions: moves,
  layout: {hexes: {left: {terrain: 'hills'}, right: {terrain: 'hills'}}}};
const context = vm.createContext({
  view: {game}, selectedSource: null, selectedType: null, selectedProgressCard: null,
  selectedActionTrack: null, selectedInventorHex: null,
  humanActions: g => g.legal_actions, layoutData: () => ({}),
  renderGame: () => { renders++; }, toast: () => {},
  confirmAction: action => { submitted = action; },
});
vm.runInContext(source('selectNumberTokenTile') + source('boardTargets'), context);
assert.deepEqual([...context.boardTargets(game).legalH], ['home']);
context.selectNumberTokenTile('home', game);
assert.equal(submitted, null);
assert.equal(context.selectedSource, 'home');
assert.equal(renders, 1);
assert.deepEqual([...context.boardTargets(game).legalH].sort(), ['home', 'left', 'right']);
context.selectNumberTokenTile('right', game);
assert.deepEqual(submitted, moves[1]);
// Revalidate the selected pair against the current view after a room update.
submitted = null;
context.selectNumberTokenTile('right', {...game, legal_actions: []});
assert.equal(submitted, null);
// A single destination can still go directly to confirmation.
context.selectedSource = null;
context.selectNumberTokenTile('home', {...game, legal_actions: [moves[0]]});
assert.deepEqual(submitted, moves[0]);
console.log('Greater Catan board selection: identical destinations and stale actions pass');
