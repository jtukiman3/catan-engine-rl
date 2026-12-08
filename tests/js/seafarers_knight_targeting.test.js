const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const app = fs.readFileSync('src/catan_engine/seafarers_web/app.js', 'utf8');
function source(name) {
  const start = app.indexOf(`function ${name}(`);
  const end = app.indexOf('\nfunction ', start + 1);
  assert.ok(start >= 0 && end > start, name);
  return app.slice(start, end) + '\n';
}
const line = prefix => { const start = app.indexOf(prefix); assert.ok(start >= 0, prefix); return app.slice(start, app.indexOf('\n', start)) + '\n'; };

// Your knight at k can promote, move to two corners, and chase the robber (two tiles) or the pirate (one sea tile).
const actions = [
  {type: 'promote_knight', vertex: 'k'},
  {type: 'move_knight', from_vertex: 'k', to_vertex: 'a'},
  {type: 'move_knight', from_vertex: 'k', to_vertex: 'b'},
  {type: 'chase_token', knight_vertex: 'k', token: 'robber', hex: 'h1'},
  {type: 'chase_token', knight_vertex: 'k', token: 'robber', hex: 'h2'},
  {type: 'chase_token', knight_vertex: 'k', token: 'pirate', hex: 's1'},
  {type: 'chase_token', knight_vertex: 'j', token: 'robber', hex: 'h1'},
];
const game = {phase: 'action', legal_actions: actions};
let dialog = null, confirmed = null, submitted = null, renders = 0, toasts = [];
const body = {className: '', querySelectorAll: () => (dialog?.html.match(/data-knight-kind="[^"]+"/g) || [])
  .map(m => (dialog.buttons[m] ||= {dataset: {knightKind: m.slice(18, -1)}}))};
const context = vm.createContext({
  view: {game, test: null}, selectedSource: null, selectedType: null, selectedProgressCard: null,
  selectedActionTrack: null, selectedInventorHex: null, selectedInventorSecond: null,
  humanActions: g => g.legal_actions || [], layoutData: () => ({}), esc: s => String(s), pretty: s => String(s),
  renderGame: () => { renders++; }, toast: t => toasts.push(t), closeDialog: () => { dialog = null; },
  openDialog: (title, html) => { dialog = {title, html, buttons: {}}; }, $: () => body, pickerGuard: () => () => true,
  actionChoiceArt: () => '', actionCost: a => (a.type === 'promote_knight' ? 'Cost: 1 Wool · 1 Ore' : ''),
  confirmAction: a => { confirmed = a; }, submit: a => { submitted = a; }, choose: list => { throw new Error(`generic dialog with ${list.length} actions`); },
  selectInventorTile: () => {}, testCommand: () => {}, selectNumberTokenTile: () => {},
});
vm.runInContext(line('const KNIGHT_KINDS=') + line('const progressTargetHints=') + ['chaseTokens', 'targetingHint', 'cancelTargeting',
  'knightActionsAt', 'knightKindLabel', 'knightMenu', 'target', 'boardTargets'].map(source).join(''), context);
const run = code => { const v = vm.runInContext(code, context); return Array.isArray(v) ? JSON.parse(JSON.stringify(v)) : v; };

// Clicking the knight: one short choice per kind, no per-tile cards and no "Knight: …" text.
run(`target("vertex","k",view.game)`);
assert.equal(dialog.title, 'Knight');
const labels = [...dialog.html.matchAll(/<strong>([^<]+)<\/strong>/g)].map(m => m[1]);
assert.deepEqual(labels, ['Promote', 'Move knight', 'Chase away the robber or pirate']);
assert.ok(!dialog.html.includes('Knight:') && !dialog.html.includes('h1'));
assert.ok(dialog.html.includes('1 Wool · 1 Ore'));

// Choosing the chase enters board targeting for this knight only.
body.querySelectorAll().find(b => b.dataset.knightKind === 'chase_token').onclick();
assert.equal(dialog, null);
assert.deepEqual(run('[selectedType,selectedSource]'), ['chase_token', 'k']);
assert.deepEqual([...run('boardTargets(view.game)').legalH].sort(), ['h1', 'h2', 's1']);
assert.equal(run('targetingHint(view.game)'), 'Choose where to send the robber or pirate');

// A glowing tile goes to the confirmation of exactly that chase; other tiles do not.
run(`target("hex","h2",view.game)`);
assert.deepEqual(confirmed, actions[4]);
confirmed = null;
run(`target("hex","zz",view.game)`);
assert.equal(confirmed, null);
assert.equal(toasts.at(-1), 'Choose a glowing tile');

// Clicking the chosen knight again cancels; so does cancelTargeting (the status line's Cancel button).
run(`target("vertex","k",view.game)`);
assert.deepEqual(run('[selectedType,selectedSource,targetingHint(view.game)]'), [null, null, null]);

// Promote is one action: it is submitted straight from the menu (its cost is on the button).
run(`target("vertex","k",view.game)`);
body.querySelectorAll().find(b => b.dataset.knightKind === 'promote_knight').onclick();
assert.deepEqual(submitted, actions[0]);

// Move knight targets the board too, with its own hint.
run(`target("vertex","k",view.game)`);
body.querySelectorAll().find(b => b.dataset.knightKind === 'move_knight').onclick();
assert.equal(run('targetingHint(view.game)'), 'Choose where to move this knight');
run(`target("vertex","b",view.game)`);
assert.deepEqual(confirmed, actions[2]);

// A knight that can only chase skips the menu; the hint names only the robber.
run('selectedType=null;selectedSource=null');
dialog = null;
run(`target("vertex","j",view.game)`);
assert.equal(dialog, null);
assert.deepEqual(run('[selectedType,selectedSource,targetingHint(view.game)]'), ['chase_token', 'j', 'Choose where to send the robber']);

// Card targeting names the target.
run('selectedType="play_progress";selectedSource=null;selectedProgressCard="MERCHANT"');
assert.equal(run('targetingHint(view.game)'), 'Place the merchant on a glowing tile');
console.log('Knight targeting: short knight menu, board-targeted chase, hints and cancel pass');
