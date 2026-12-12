(() => {
  'use strict';
  const {levels, CAPACITY, create, act, canPick, solve} = StarIsles;
  const $ = query => document.querySelector(query);
  const icon = k => `<svg aria-hidden="true" viewBox="0 0 64 64"><use href="#i${k}"/></svg>`;
  const names = ['星星','行星','火箭','月亮','飞碟','外星人','爱心','宝石','彗星','太阳','卫星','花朵','药水','地球'];
  const board = $('#board'), tray = $('#tray'), shelf = $('#shelf'), dialog = $('#modal');
  const tools = [...$('#tools').querySelectorAll('button')];
  const noMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const storageKey = 'star-isles-v1';
  const seeds = [2817, 4933, 157, 7291, 1681, 823];
  let state, moves, sound, notice, hintId, audio;
  let saves = {}, completed = new Set();

  function stars() {
    const sky = $('#stars');
    let seed = 123;
    const rand = () => ((seed = seed * 16807 % 2147483647) / 2147483647);
    for (let i = 0; i < 220; i++) {
      const star = document.createElement('i');
      const size = i < 18 ? 7 + rand() * 14 : 1 + rand() * 2;
      star.style.cssText = `top:${rand()*100}%;left:${rand()*100}%;width:${size}px;height:${size}px;opacity:${.23 + rand() * .73};animation-delay:-${rand()*6}s`;
      if (i < 18) star.className = 'glint';
      sky.append(star);
    }
  }

  function chime(notes) {
    if (!sound || !window.AudioContext) return;
    try {
      audio ??= new AudioContext();
      if (audio.state === 'suspended') audio.resume().catch(() => {});
      const now = audio.currentTime;
      notes.forEach((freq, i) => {
        const oscillator = audio.createOscillator(), gain = audio.createGain();
        const start = now + i * .075;
        oscillator.frequency.value = freq;
        gain.gain.setValueAtTime(.001, start);
        gain.gain.exponentialRampToValueAtTime(.086, start + .012);
        gain.gain.exponentialRampToValueAtTime(.001, start + .25);
        oscillator.connect(gain).connect(audio.destination);
        oscillator.start(start);
        oscillator.stop(start + .26);
      });
    } catch { /* Audio is optional, including in embedded webviews. */ }
  }

  // Store only the seed and accepted commands. Replay through the real reducer so
  // stale or corrupt saves cannot inject impossible blocker masks or duplicate cards.
  function save() {
    saves[state.level] = {seed: state.seed, moves};
    if (state.status === 'won') completed.add(state.level);
    try {
      localStorage.setItem(storageKey, JSON.stringify({active: state.level, saves, sound, completed: [...completed]}));
    } catch { /* Private windows may disable local storage. */ }
  }

  function start(level, newSeed) {
    dialog.close();
    const saved = saves[level];
    const valid = newSeed == null && saved && Number.isInteger(saved.seed) &&
      Array.isArray(saved.moves) && saved.moves.length <= levels[level].tiles.length + 10;
    const seed = valid ? saved.seed : newSeed ?? seeds[level];
    state = create(level, seed);
    moves = [];
    if (valid) {
      for (const command of saved.moves) {
        const next = act(state, command);
        if (next === state) {
          state = create(level, seed);
          moves = [];
          break;
        }
        state = next;
        moves.push(command);
      }
    }
    board.replaceChildren();
    for (const t of state.board.tiles) {
      const button = document.createElement('button');
      button.dataset.id = t.id;
      button.style.cssText = `--x:${t.x};--y:${t.y};--z:${t.z}`;
      board.append(button);
    }
    $('#number').textContent = `第 ${level + 1} 关`;
    $('#name').textContent = state.board.name;
    $('#levelBtn').ariaLabel = `第 ${level + 1} 关 ${state.board.name}，选择关卡`;
    $('#audio use').setAttribute('href', sound ? '#sound' : '#mute');
    $('#audio').title = $('#audio').ariaLabel = sound ? '关闭声音' : '开启声音';
    hintId = null;
    render();
    save();
    if (state.status !== 'playing') end();
  }

  function sixSingles() {
    return new Set(state.tray.map(i => state.faces[i])).size === CAPACITY - 1;
  }

  function message(text, warn = false) {
    clearTimeout(notice);
    const n = state.tray.length;
    const label = $('#message');
    label.classList.toggle('warn', warn || n >= 5);
    if (text) {
      label.textContent = text;
      notice = setTimeout(() => message(), 2800);
    } else if (state.status !== 'playing') {
      label.textContent = state.status === 'won' ? '已通关 · 点上方关卡名切换' : '槽位已满 · 可重新开始';
    } else if (sixSingles()) {
      label.textContent = '六张各不相同，' + (state.hold ? '请先暂存' : state.undo && state.previous ? '请先撤回' : '请重试');
    } else if (n >= 5) {
      label.textContent = n === 6 ? '仅剩 1 格，先凑三张！' : '还剩 2 格，小心选择';
    } else if (state.shelf.length) {
      label.textContent = '暂存区 · 点击收回';
    } else {
      label.textContent = state.cleared === 0 ? '点击亮牌，凑齐 3 张相同图案消除' : `收集槽  ${n} / 7`;
    }
  }

  function paint(button, id, available) {
    const face = state.faces[id];
    button.className = 'tile' + (available ? '' : ' blocked') + (id === hintId ? ' hinted' : '');
    button.tabIndex = available ? 0 : -1;
    button.setAttribute('aria-disabled', !available);
    button.ariaLabel = names[face] + (available ? '' : '，被遮挡');
    if (button.dataset.face !== String(face)) {
      button.dataset.face = face;
      button.innerHTML = icon(face);
    }
  }

  function render() {
    const total = state.faces.length;
    $('progress').max = total;
    $('progress').value = state.cleared;
    $('#progress').textContent = `${state.cleared} / ${total}`;
    for (const t of state.board.tiles) {
      const el = board.children[t.id];
      el.hidden = !(state.live & t.bit);
      if (!el.hidden) paint(el, t.id, canPick(state, t.id));
    }
    shelf.replaceChildren();
    shelf.hidden = !state.shelf.length;
    for (const id of state.shelf) {
      const el = document.createElement('button');
      el.dataset.id = id;
      paint(el, id, canPick(state, id));
      shelf.append(el);
    }
    tray.classList.toggle('danger', state.tray.length >= 6);
    tray.replaceChildren();
    for (let i = 0; i < CAPACITY; i++) {
      const slot = document.createElement('div');
      slot.className = 'slot';
      const id = state.tray[i];
      if (id !== undefined) {
        slot.classList.add('filled');
        slot.dataset.card = id;
        slot.innerHTML = icon(state.faces[id]);
        slot.ariaLabel = names[state.faces[id]];
      }
      tray.append(slot);
    }
    for (const button of tools) {
      const key = button.dataset.action;
      const spent = state[key] === 0;
      if (key !== 'hint') button.querySelector('b').textContent = state[key];
      button.classList.toggle('spent', spent);
      button.disabled = spent || (key === 'undo'
        ? !state.previous || state.status === 'won'
        : state.status !== 'playing' || (key === 'hold' && !state.tray.length));
    }
    message();
  }

  function animate(el, frames, duration, remove = false) {
    if (noMotion.matches || !el.animate) {
      if (remove) el.remove();
      return;
    }
    const animation = el.animate(frames, {duration, easing: 'cubic-bezier(.2,.68,.26,1)'});
    if (remove) animation.onfinish = animation.oncancel = () => el.remove();
  }

  function fly(face, a, b, vanish) {
    const particle = document.createElement('div');
    particle.className = 'flying';
    particle.innerHTML = icon(face);
    particle.style.cssText = `left:${a.x}px;top:${a.y}px;width:${a.width}px;height:${a.height}px;`;
    document.body.append(particle);
    const x = b.x - a.x + (b.width - a.width)/2, y = b.y - a.y + (b.height - a.height)/2;
    const move = `translate(${x}px,${y}px)`;
    animate(particle, [
      {transform: 'scale(1)'},
      {transform: `${move} scale(${b.width / a.width})`, offset: .8},
      {transform: `${move} scale(${vanish ? .2 : b.width / a.width})`, opacity: vanish ? 0 : 1},
    ], 240, true);
  }

  function burst(rect, count = 14) {
    if (noMotion.matches) return;
    for (let i = 0; i < count; i++) {
      const p = document.createElement('i'), angle = i * 2 * Math.PI / count;
      p.className = 'burst';
      const radius = rect.width * (.74 + Math.random() * .8);
      p.style.left = rect.x + rect.width / 2 - 6 + 'px';
      p.style.top = rect.y + rect.height / 2 - 6 + 'px';
      p.style.background = ['#ffdb56','#5dfff9','#ffa7e0','#fff'][i % 4];
      document.body.append(p);
      animate(p, [
        {opacity: 0}, {opacity: 1, offset: .18},
        {transform: `translate(${Math.cos(angle)*radius}px,${Math.sin(angle)*radius}px) rotate(150deg) scale(.2)`, opacity: 0},
      ], 580, true);
    }
  }

  function suggest() {
    const answer = solve(state);
    if (answer.kind === 'solved') {
      // Continue this verified route on the next request if the player followed it.
      state = {...state, route: answer.path};
      hintId = answer.path[0];
      render();
      message(`点选发光的${names[state.faces[hintId]]} · 已找到通关路线`);
      chime([660, 880]);
      return;
    }
    const rescue = state.hold && state.tray.length ? '可先暂存' :
      state.undo && state.previous ? '可先撤回' : state.shuffle && !sixSingles() ? '可尝试洗牌' : '可重开本局';
    message((answer.kind === 'limit' ? '搜索达到上限，' : '只靠点牌无法通关，') + rescue, true);
  }

  function play(command, source) {
    if (command === 'hint') return suggest();
    const before = state;
    const next = act(state, command);
    if (before === next) {
      if (command === 'shuffle') message(sixSingles() ? '六张各不相同，洗牌也无法消除' : '牌面未改变，洗牌次数已保留', true);
      return;
    }
    const src = source?.getBoundingClientRect();
    const hit = next.cleared > before.cleared;
    const k = before.faces[command];
    const matched = hit ? before.tray.flatMap((id, i) =>
      before.faces[id] === k ? [tray.children[i].getBoundingClientRect()] : []) : [];
    const keyboard = source && document.activeElement === source && source.matches(':focus-visible');
    state = next;
    moves.push(command);
    hintId = null;
    render();
    save();
    if (src) {
      const index = hit ? before.tray.findIndex(i => before.faces[i] === k) : state.tray.indexOf(command);
      const slot = tray.children[index], target = slot.getBoundingClientRect();
      fly(k, src, target, hit);
      if (hit) {
        for (const rect of matched) fly(k, rect, target, true);
        burst(target);
        chime([523, 659, 784, 1047]);
      } else {
        animate(slot, [{opacity: 0}, {opacity: 0, offset: .7}, {opacity: 1}], 200);
        chime([330 + 46 * next.tray.length]);
      }
      if (keyboard) focusNearest(src);
    } else {
      chime([523, 784]);
      if (command === 'shuffle') {
        for (const el of board.querySelectorAll('.tile:not([hidden])')) {
          animate(el, [{transform:'rotateY(90deg)'}, {transform:'none'}], 320);
        }
        message('洗牌完成 · 已验证新路线');
      } else if (command === 'undo') message('已撤回上一步');
    }
    if (next.status !== 'playing') end();
  }

  function pick(event) {
    const el = event.target.closest('.tile');
    if (!el || state.status !== 'playing') return;
    const id = Number(el.dataset.id);
    if (canPick(state, id)) play(id, el);
    else {
      const above = state.board.tiles[id].above & state.live;
      for (const t of state.board.tiles) {
        if ((t.bit & above) && canPick(state, t.id)) {
          animate(board.children[t.id], [{transform:'translateY(-7px)'}, {transform:'none'}], 400);
        }
      }
      message('上层还有亮牌压着它');
    }
  }

  function focusNearest(origin, dx = 0, dy = 0) {
    let best = Infinity, target;
    for (const el of document.querySelectorAll('.tile:not([hidden]):not(.blocked)')) {
      const b = el.getBoundingClientRect();
      const x = b.left - origin.left, y = b.top - origin.top;
      if ((dx || dy) && dx*x + dy*y <= 1) continue;
      const score = Math.hypot(x,y) + Math.abs(dy*x - dx*y);
      if (score < best) { best = score; target = el; }
    }
    target?.focus({preventScroll: true});
  }

  function modal(art, title, text, buttons) {
    $('#modalArt').innerHTML = icon(art);
    $('#modalTitle').textContent = title;
    $('#modalText').innerHTML = text;
    const options = $('#options');
    options.replaceChildren();
    for (const [label, callback, style] of buttons) {
      const btn = document.createElement('button');
      btn.className = style || '';
      btn.innerHTML = label;
      btn.onclick = () => { dialog.close(); callback(); };
      options.append(btn);
    }
    dialog.showModal();
    options.querySelector('.primary')?.focus({preventScroll:true});
  }

  function selectLevel() {
    modal(1, '选择星屿', '各关进度独立保存', levels.map((l, i) =>
      [`${i + 1}　${l.name}<span>${completed.has(i) ? '★ 已通关' : l.tiles.length + ' 张'} </span>`,
       () => start(i), 'stage' + (state.level === i ? ' primary' : '')]));
  }

  function restart() { start(state.level, state.seed); }
  function newDeal() { start(state.level, crypto.getRandomValues(new Uint32Array(1))[0]); }

  function end() {
    const won = state.status === 'won', last = state.level === levels.length - 1;
    if (won) {
      chime([523, 659, 784, 1047, 1319]);
      modal(0, completed.size === levels.length ? '点亮了全部星屿！' : '星屿已点亮！',
        `${state.board.name} · 消除了 ${state.cleared} 张牌<br>使用了 ${3 - state.hold - state.shuffle - state.undo} 次道具`,
        [[last ? '选择星屿' : '前往下一关', last ? selectLevel : () => start(state.level + 1), 'primary'], ['换一局', newDeal]]);
    } else {
      chime([392, 330, 262]);
      const choices = [['同局重试', restart, 'primary'], ['换一局', newDeal]];
      if (state.undo) {
        choices[0][2] = '';
        choices.unshift(['撤回最后一步', () => play('undo'), 'primary']);
      }
      modal(3, '收集槽已满', `已经消除 ${state.cleared} / ${state.faces.length} 张<br>试试先收集快凑齐的图案。`, choices);
    }
  }

  function init() {
    stars();
    let level = 0;
    sound = true;
    try {
      const data = JSON.parse(localStorage.getItem(storageKey));
      if (Number.isInteger(data?.active) && levels[data.active] && data.saves && Array.isArray(data.completed)) {
        level = data.active;
        saves = {...data.saves};
        completed = new Set(data.completed.filter(i => Number.isInteger(i) && levels[i]));
        sound = data.sound !== false;
      }
    } catch { /* Start fresh. */ }
    board.addEventListener('click', pick);
    shelf.addEventListener('click', pick);
    for (const button of tools) button.onclick = () => play(button.dataset.action);
    $('#audio').onclick = () => {
      sound = !sound;
      $('#audio use').setAttribute('href', sound ? '#sound' : '#mute');
      $('#audio').title = $('#audio').ariaLabel = sound ? '关闭声音' : '开启声音';
      chime([523, 784]);
      save();
    };
    $('#levelBtn').onclick = selectLevel;
    $('#reset').onclick = () => modal(2, '重新启程', '将重置本关进度和道具。', [
      ['同局重试', restart, 'primary'], ['换一局', newDeal],
    ]);
    $('#helpBtn').onclick = () => modal(5, '怎么玩', `
      <p><strong>先点亮牌</strong>　取走上层的牌，下面的牌完全露出后才能点。</p>
      <p><strong>凑三张</strong>　相同图案自动归组、消除。槽满 7 格仍未消除就会失败。</p>
      <p><strong>暂存</strong>　把左侧最多 3 张移到槽外，点它们就能收回。通关时也要清空暂存区。</p>
      <p><strong>撤回</strong>　还原上一次点牌。<strong>洗牌</strong>　保留槽内牌，重排棋盘与暂存区。三种道具每局各一次。</p>
      <p><strong>提示</strong>　不限次数。点击上方关卡名切换星屿。</p>`,
      [['知道了', () => {}, 'primary']]);
    $('#closeBtn').onclick = () => dialog.close();
    document.addEventListener('keydown', e => {
      if (dialog.open || !e.target.matches('.tile')) return;
      const direction = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]}[e.key];
      if (direction) {
        e.preventDefault();
        focusNearest(e.target.getBoundingClientRect(), ...direction);
      }
    });
    start(level);
  }
  init();
})();
