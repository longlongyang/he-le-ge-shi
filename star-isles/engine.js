// Deterministic rules shared by the browser and the Node tests. No DOM, timers or I/O.
const StarIsles = (() => {
  'use strict';
  const CAPACITY = 7;
  const bit = i => 1n << BigInt(i);

  // Positions are in half-tile units. Each row is centred on the same vertical axis.
  function rows(...widths) {
    return widths.flatMap((width, row) => Array.from({length: width}, (_, col) =>
      [7 - width + 2 * col, 6 - widths.length + 2 * row]));
  }

  function layout(name, kinds, pressure, layers) {
    const tiles = [];
    for (const [z, layer] of layers.entries()) {
      for (const [x, y] of layer) {
        const id = tiles.length;
        const tile = {id, x, y, z, bit: bit(id), above: 0n, below: []};
        for (const lower of tiles) {
          if (Math.abs(lower.x - x) >= 2 || Math.abs(lower.y - y) >= 2) continue;
          if (lower.z === z) throw new Error('Overlapping tiles on the same layer');
          lower.above |= tile.bit;
          tile.below.push(lower.id);
        }
        tiles.push(tile);
      }
    }
    if (tiles.length % 3) throw new Error('Incomplete set of triples');
    return {name, kinds, pressure, tiles, all: bit(tiles.length) - 1n};
  }

  const wide = rows(3, 5, 7, 7, 5, 3);
  const ring = rows(5, 7, 7, 7, 7, 5).filter(([x, y]) => Math.abs(x - 6) >= 3 || Math.abs(y - 5) >= 3);
  const wings = rows(7, 7, 7, 7).filter(([x]) => x !== 6);
  const core = rows(4, 6, 6, 4);
  const steps = rows(3, 5, 5, 5, 3);
  const levels = [
    layout('星尘港', 6, 3, [wide, rows(4, 4, 4), rows(3)]),
    layout('月牙湾', 8, 4, [wide, core, rows(3, 3, 3), rows(2, 2)]),
    layout('双子礁', 10, 5, [wide, wings, core, rows(4, 4, 4, 4)]),
    layout('引力环', 11, 5, [ring, wide, ring, rows(4, 6, 4)]),
    layout('极光塔', 12, 6, [wide, core, wide, steps, core, rows(3, 5, 3)]),
    layout('星云之巅', 14, 6, [wide, wings, wide, core, steps, core, rows(4, 4, 4), rows(3, 5, 3)]),
  ];

  function random(seed) {
    let x = seed >>> 0;
    return n => {
      x = (x + 0x6D2B79F5) >>> 0;
      let y = Math.imul(x ^ (x >>> 15), x | 1);
      y ^= y + Math.imul(y ^ (y >>> 7), y | 61);
      return Math.floor((((y ^ (y >>> 14)) >>> 0) / 4294967296) * n);
    };
  }

  function canPick(s, id) {
    if (!Number.isInteger(id)) return false;
    const t = s.board.tiles[id];
    return !!t && s.status === 'playing' &&
      (s.shelf.includes(id) || (!!(s.live & t.bit) && !(s.live & t.above)));
  }

  // Randomized Kahn traversal. A card is released only on removal of its LAST blocker.
  function peel(board, live, shelf, rand) {
    const ready = shelf.slice();
    for (const t of board.tiles) {
      if ((t.bit & live) && !(t.above & live)) ready.push(t.id);
    }
    const order = [];
    while (ready.length) {
      const [id] = ready.splice(rand(ready.length), 1);
      order.push(id);
      const tile = board.tiles[id];
      if (!(tile.bit & live)) continue; // a shelf tile no longer covers anything
      live ^= tile.bit;
      for (const j of tile.below) {
        const child = board.tiles[j];
        if ((child.bit & live) && !(child.above & live)) ready.push(j);
      }
    }
    if (live) throw new Error('Cyclic board');
    return order;
  }

  function histogram(ids, faces, kinds) {
    const counts = Array(kinds).fill(0);
    for (const i of ids) counts[faces[i]]++;
    return counts;
  }

  // Assign faces along a legal path, always maintaining room for the next triple.
  // At the pressure limit we must already have a pair. Its third copy is guaranteed
  // by the invariant (pool[k] + tray[k]) % 3 === 0. The same holds after a shuffle.
  function deal(s, rand) {
    const {board, live, shelf, tray} = s;
    const route = peel(board, live, shelf, rand);
    const faces = s.faces.slice();
    const pool = histogram(route, faces, board.kinds);
    const held = histogram(tray, faces, board.kinds);
    const ceiling = tray.length ? CAPACITY - 1 : board.pressure;
    let size = tray.length;
    for (const id of route) {
      const candidates = [];
      const hasPair = held.includes(2);
      for (let k = 0; k < pool.length; k++) {
        if (!pool[k]) continue;
        if (size >= ceiling && held[k] !== 2) continue;
        if (size + 1 === ceiling && !hasPair && !held[k]) continue;
        candidates.push(k);
      }
      if (!candidates.length) return null; // six distinct singles: no permutation can help
      const k = candidates[rand(candidates.length)];
      faces[id] = k;
      pool[k]--;
      held[k] = (held[k] + 1) % 3;
      size += held[k] ? 1 : -2;
    }
    const result = {...s, faces, route};
    if (!verifies(result, route)) throw new Error('Deal has no valid witness');
    return result;
  }

  function create(level = 0, seed = 1) {
    const board = levels[level], rand = random(seed);
    const kinds = Array.from({length: board.kinds}, (_, i) => i);
    for (let i = kinds.length - 1; i; i--) {
      const j = rand(i + 1);
      [kinds[i], kinds[j]] = [kinds[j], kinds[i]];
    }
    const faces = board.tiles.map(t => kinds[Math.floor(t.id / 3) % board.kinds]);
    return deal({board, level, seed: seed >>> 0, faces, live: board.all, tray: [], shelf: [],
      cleared: 0, status: 'playing', previous: null, undo: 1, hold: 1, shuffle: 1}, rand);
  }

  function pick(s, id) {
    if (!canPick(s, id)) return s;
    const face = s.faces[id], tray = s.tray.slice();
    const first = tray.findIndex(i => s.faces[i] === face);
    const triple = first >= 0 && first + 1 < tray.length && s.faces[tray[first + 1]] === face;
    if (triple) tray.splice(first, 2);
    else tray.splice(first < 0 ? tray.length : first + 1, 0, id);
    const cleared = s.cleared + (triple ? 3 : 0);
    const status = cleared === s.faces.length ? 'won' : tray.length >= CAPACITY ? 'lost' : 'playing';
    return {...s, live: s.live & ~bit(id), shelf: s.shelf.filter(i => i !== id), tray, cleared, status,
      previous: s.undo ? {...s, previous: null} : null,
      route: s.route[0] === id ? s.route.slice(1) : []};
  }

  function act(s, action) {
    if (action === 'undo' && s.previous && s.undo && s.status !== 'won') {
      return {...s.previous, undo: 0};
    }
    if (s.status !== 'playing') return s;
    if (action === 'hold' && s.hold && s.tray.length) {
      return {...s, shelf: s.tray.slice(0, 3), tray: s.tray.slice(3), hold: 0, previous: null, route: []};
    }
    if (action === 'shuffle' && s.shuffle) {
      const rand = random(s.seed ^ 0xA53C9187 ^ s.cleared);
      for (let n = 0; n < 4; n++) {
        const next = deal(s, rand);
        if (!next) return s;
        if (next.faces.some((f, i) => f !== s.faces[i])) {
          return {...next, shuffle: 0, previous: null};
        }
      }
      return s;
    }
    return pick(s, action);
  }

  function verifies(s, path) {
    for (const id of path) {
      if (!canPick(s, id)) return false;
      s = pick(s, id);
    }
    return s.status === 'won' && !s.live && !s.shelf.length && !s.tray.length;
  }

  // Exact click-only DFS with a hard expansion budget. For one fixed starting state
  // each remaining set determines every tray count modulo three (order is irrelevant).
  // A completed set can thus be memoized by one BigInt, without hashing collisions.
  function solve(s, budget = 12000) {
    if (s.status === 'won') return {kind: 'solved', path: [], nodes: 0};
    if (s.status === 'lost') return {kind: 'stuck', path: [], nodes: 0};
    if (s.route.length) return {kind: 'solved', path: s.route.slice(), nodes: 0};
    const {board, faces} = s;
    const ready = board.tiles.filter(t => canPick(s, t.id));
    const held = histogram(s.tray, faces, board.kinds);
    const dead = new Set(), path = [];
    let nodes = 0, stopped = false;
    function visit(live, shelf, size, frontier) {
      const key = live | shelf;
      if (!key) return size === 0;
      if (dead.has(key)) return false;
      if (nodes >= budget) {
        stopped = true;
        return false;
      }
      nodes++;
      const choices = [];
      const equivalent = new Set();
      for (const t of frontier) {
        const k = faces[t.id], count = held[k];
        if (count < 2 && size === CAPACITY - 1) continue;
        const opens = [];
        let covers = 0;
        if (t.bit & live) {
          for (const j of t.below) {
            const child = board.tiles[j];
            if (!(live & child.bit)) continue;
            covers++;
            if ((child.above & live) === t.bit) opens.push(child);
          }
        }
        // Same-face tiles covering nothing have identical future effects.
        if (!covers) {
          if (equivalent.has(k)) continue;
          equivalent.add(k);
        }
        choices.push({id: t.id, opens, score: count * 8 + opens.length * 3 + Math.min(2, covers)});
      }
      choices.sort((a, b) => b.score - a.score);
      for (const {id, opens} of choices) {
        const k = faces[id], old = held[k];
        held[k] = (old + 1) % 3;
        path.push(id);
        const next = frontier.filter(t => t.id !== id).concat(opens);
        const mask = ~board.tiles[id].bit;
        if (visit(live & mask, shelf & mask, size + (old === 2 ? -2 : 1), next)) return true;
        path.pop();
        held[k] = old;
        if (stopped) return false;
      }
      dead.add(key);
      return false;
    }
    const ok = visit(s.live, s.shelf.reduce((mask, i) => mask | bit(i), 0n), s.tray.length, ready);
    if (ok && !verifies(s, path)) throw new Error('Illegal search result');
    return {kind: ok ? 'solved' : stopped ? 'limit' : 'stuck', path, nodes};
  }

  return {CAPACITY, levels, canPick, create, act, solve};
})();
if (typeof module !== 'undefined') module.exports = StarIsles;
