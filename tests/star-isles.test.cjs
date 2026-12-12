'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {levels, canPick, create, act, solve} = require('../star-isles/engine.js');

const indices = s => s.board.tiles.filter(t => canPick(s, t.id)).map(t => t.id);
const overlaps = (top, bottom) => top.z > bottom.z &&
  Math.min(top.x + 2, bottom.x + 2) > Math.max(top.x, bottom.x) &&
  Math.min(top.y + 2, bottom.y + 2) > Math.max(top.y, bottom.y);

function replay(s, path) {
  const idSet = new Set(path);
  assert.equal(path.length, idSet.size);
  for (const id of path) {
    assert.ok(canPick(s, id));
    const next = act(s, id);
    assert.ok(next.tray.length < 7);
    assert.equal(next.cleared + next.tray.length, s.cleared + s.tray.length + 1);
    s = next;
  }
  assert.equal(s.status, 'won');
  assert.equal(s.live, 0n);
  assert.equal(s.shelf.length + s.tray.length, 0);
  assert.equal(s.cleared, s.faces.length);
}

test('every edge matches independent geometry, including touching edges and multiple blockers', () => {
  for (const level of levels) {
    for (const tile of level.tiles) {
      const above = level.tiles.filter(other => overlaps(other, tile));
      assert.equal(tile.above, above.reduce((m, t) => m | (1n << BigInt(t.id)), 0n));
      assert.deepEqual(tile.below, level.tiles.filter(t => overlaps(tile, t)).map(t => t.id));
    }
  }
  let s = create(0);
  const covered = s.board.tiles.find(t => t.above && (t.above & (t.above - 1n)));
  assert.equal(act(s, covered.id), s);
  const blocker = s.board.tiles.find(t => (t.bit & covered.above) && canPick(s, t.id));
  s = act(s, blocker.id);
  assert.equal(canPick(s, covered.id), false);
  assert.equal(act(s, blocker.id), s);
  for (const invalid of [-1, 55, 0.5, '3', null, undefined, NaN]) assert.equal(act(s, invalid), s);
});

test('1,200 reproducible deals have legal, replayable click-only solutions', () => {
  for (const [l, board] of levels.entries()) {
    assert.equal(new Set(Array.from({length: 12}, (_, i) => create(l, i).faces.join())).size, 12);
    for (let seed = 0; seed < 200; seed++) {
      const s = create(l, seed * 2654435761);
      assert.deepEqual(create(l, s.seed).faces, s.faces);
      assert.equal(new Set(s.faces).size, board.kinds);
      assert.equal(s.route.length, board.tiles.length);
      for (const k of new Set(s.faces)) assert.equal(s.faces.filter(x => x === k).length % 3, 0);
      replay(s, s.route);
    }
  }
});

function startWith(kinds) {
  const s = create(0, 5);
  const ids = indices(s).slice(0, kinds.length);
  ids.forEach((id, i) => { s.faces[id] = kinds[i]; });
  return {s: {...s, route: []}, ids};
}

test('seventh card resolves a triple before checking capacity, undo restores all three', () => {
  const {s, ids} = startWith([0, 1, 2, 3, 4, 0, 0, 5]);
  const six = ids.slice(0, 6).reduce(act, s);
  assert.deepEqual(six.tray, [ids[0], ids[5], ...ids.slice(1, 5)]);
  const hit = act(six, ids[6]), loss = act(six, ids[7]);
  assert.equal(hit.status, 'playing');
  assert.equal(hit.cleared, 3);
  assert.equal(hit.tray.length, 4);
  assert.equal(loss.status, 'lost');
  assert.equal(act(loss, ids[6]), loss);
  for (const state of [hit, loss]) {
    const back = act(state, 'undo');
    assert.deepEqual(back.tray, six.tray);
    assert.equal(back.live, six.live);
    assert.equal(back.cleared, 0);
    assert.equal(back.undo, 0);
    assert.equal(act(back, 'undo'), back);
  }
});

test('a stored card never re-blocks its neighbour, undo returns it to the shelf', () => {
  let s = create(0);
  const id = indices(s).find(i => s.board.tiles[i].below.length);
  const picked = act(s, id);
  s = act(picked, 'hold');
  assert.equal(s.live, picked.live);
  assert.deepEqual(s.shelf, [id]);
  assert.equal(act(s, 'hold'), s);
  const restored = act(act(s, id), 'undo');
  assert.deepEqual(restored.shelf, [id]);
  assert.equal(restored.live, picked.live);
  assert.equal(restored.tray.length, 0);
});

test('shuffling keeps tray and multiplicities, including moved cards, and provides a new witness', () => {
  for (let seed = 0; seed < 50; seed++) {
    for (const l of levels.keys()) {
      let s = create(l, seed);
      for (let i = 0; i < 5; i++) s = act(s, s.route[0]);
      if (seed % 2) s = act(s, 'hold');
      const t = act(s, 'shuffle');
      assert.equal(t.live, s.live);
      assert.deepEqual(t.shelf, s.shelf);
      assert.deepEqual(t.tray, s.tray);
      assert.deepEqual(t.tray.map(i => t.faces[i]), s.tray.map(i => s.faces[i]));
      assert.deepEqual(t.faces.slice().sort(), s.faces.slice().sort());
      assert.notDeepEqual(s.faces, t.faces);
      assert.equal(act(t, 'shuffle'), t);
      replay(t, t.route);
    }
  }
});

test('six singles have no safe click, shuffle is refused without charging, hold can rescue', () => {
  let s = create(0, 412);
  for (let k = 0; k < 6; k++) s = act(s, indices(s).find(id => s.faces[id] === k));
  assert.equal(s.tray.length, 6);
  assert.equal(solve(s).kind, 'stuck');
  assert.equal(act(s, 'shuffle'), s);
  const rescued = act(s, 'hold');
  assert.equal(rescued.shelf.length, 3);
  replay(rescued, solve(rescued).path);
});

test('search budget exhaustion differs from impossibility, and a hint works off-route', () => {
  const s = create(0, 412);
  const changed = act(s, indices(s).find(id => id !== s.route[0]));
  assert.equal(solve(changed, 0).kind, 'limit');
  const solution = solve(changed);
  assert.ok(solution.nodes > 0);
  replay(changed, solution.path);
});

// A deliberately slow oracle for small endgames. It recomputes visibility from
// coordinates and counts from IDs, without using bit masks or the game reducer.
function brute(tiles, faces, tray) {
  if (!tiles.length) return !tray.length;
  for (const t of tiles) {
    if (tiles.some(u => overlaps(u, t))) continue;
    const k = faces[t.id];
    let next = tray.concat(k);
    if (next.filter(x => x === k).length === 3) next = next.filter(x => x !== k);
    if (next.length < 7 && brute(tiles.filter(u => u !== t), faces, next)) return true;
  }
  return false;
}

test('memoized hints agree with brute force on small partially blocked endgames', () => {
  const seen = new Set();
  for (let i = 0; i < 200; i++) {
    const s = create(i % levels.length, i);
    const radius = t => Math.abs(t.x - 6) + Math.abs(t.y - 5);
    const active = s.board.tiles.slice().sort((a,b) => radius(a) - radius(b)).slice(0, 7);
    s.live = active.reduce((m, t) => m | t.bit, 0n);
    s.route = [];
    s.tray = s.board.tiles.filter(t => !active.includes(t)).slice(0, 5).map(t => t.id);
    s.cleared = s.faces.length - 12;
    const ids = active.map(t => t.id).concat(s.tray);
    // The same multiset of four triples, with no pre-existing triple in the tray.
    let x = i + 1;
    for (let j = ids.length - 1; j; j--) {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
      const k = x % (j + 1);
      [ids[k], ids[j]] = [ids[j], ids[k]];
    }
    ids.forEach((id, j) => { s.faces[id] = Math.floor(j / 3); });
    s.tray.sort((a, b) => s.faces[a] - s.faces[b]);
    const held = s.tray.map(id => s.faces[id]);
    if (held.some(k => held.filter(x => x === k).length === 3)) continue;
    const solvable = brute(active, s.faces, held);
    const answer = solve(s);
    seen.add(answer.kind);
    assert.equal(answer.kind, solvable ? 'solved' : 'stuck');
    if (solvable) replay(s, answer.path);
  }
  assert.equal(seen.has('solved'), true);
  assert.equal(seen.has('stuck'), true);
});
