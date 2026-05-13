// Game-Solvers — UI + Pyodide orchestration.
// All Python solvers live in Scripts/. We fetch them at runtime and expose
// thin wrapper functions defined in PY_GLUE that return JSON-friendly dicts.

(() => {
  // ---------- state ----------
  const state = {
    mode: 'cardinal',                 // 'ordinal' | 'cardinal'
    players: 2,                       // 2 or n>=3
    activeTab: 'grid',
    rows: 2, cols: 2,
    nSizes: [2, 2, 2],                // n-player action sizes
    nActionLabels: null,              // optional n-player action labels from presets
    nPayoffs: null,                   // n-player flat payoff vectors (per player)
    nplayerInitialized: false,
    nplayerCoreReady: false,
    nplayerCoreLoadingPromise: null,
    nplayerCorePreloadScheduled: false,
    pyodide: null,
    pyReady: false,
    pyLoadingPromise: null,
    resultFormat: 'exact',
    lastRenderJobs: null,
    lastSolvedInput: null,
    lastSolvedPlayers: 2,
    exportPanelMode: null,
  };
  const MAX_PROFILE_TABLE_ROWS = 512;
  const MAX_NPLAYER_PROFILES = 4096;

  // ---------- DOM helpers ----------
  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, children = []) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') e.className = v;
      else if (k === 'style') e.style.cssText = v;
      else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const c of [].concat(children)) {
      if (c == null) continue;
      e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    }
    return e;
  };

  // ---------- status banner ----------
  function setStatus(kind, msg) {
    const s = $('status');
    s.className = 'status show ' + kind;
    s.textContent = msg;
  }
  function clearStatus() {
    const s = $('status');
    s.className = 'status';
    s.textContent = '';
  }

  // ---------- bimatrix grid ----------
  function buildGrid(rows, cols, U1, U2) {
    const g = $('bimatrixGrid');
    g.innerHTML = '';
    g.style.gridTemplateColumns = `auto repeat(${cols}, auto)`;
    g.appendChild(el('div'));
    for (let j = 0; j < cols; j++) g.appendChild(el('div', {class: 'col-label'}, `c${j+1}`));
    for (let i = 0; i < rows; i++) {
      g.appendChild(el('div', {class: 'row-label'}, `r${i+1}`));
      for (let j = 0; j < cols; j++) {
        const v1 = U1?.[i]?.[j] ?? 0;
        const v2 = U2?.[i]?.[j] ?? 0;
        const cell = el('div', {class: 'cell'}, [
          el('input', {type: 'text', value: String(v1), 'data-r': i, 'data-c': j, 'data-p': '1'}),
          el('input', {type: 'text', value: String(v2), 'data-r': i, 'data-c': j, 'data-p': '2'}),
        ]);
        g.appendChild(cell);
      }
    }
    state.rows = rows; state.cols = cols;
    $('gridRows').value = rows;
    $('gridCols').value = cols;
  }
  function readGrid() {
    const inputs = $('bimatrixGrid').querySelectorAll('input');
    const U1 = Array.from({length: state.rows}, () => Array(state.cols).fill(0));
    const U2 = Array.from({length: state.rows}, () => Array(state.cols).fill(0));
    inputs.forEach(inp => {
      const r = +inp.dataset.r, c = +inp.dataset.c, p = inp.dataset.p;
      const v = inp.value.trim();
      if (!v) return;
      if (p === '1') U1[r][c] = v;
      else U2[r][c] = v;
    });
    return {U1, U2};
  }
  function randomPayoffMatrices(rows, cols, min = 0, max = 20) {
    const rand = () => Math.floor(Math.random() * (max - min + 1)) + min;
    return {
      U1: Array.from({length: rows}, () => Array.from({length: cols}, rand)),
      U2: Array.from({length: rows}, () => Array.from({length: cols}, rand)),
    };
  }

  // ---------- parsers ----------
  function parseNumberToken(tok) {
    tok = String(tok).trim();
    if (tok === '') throw new Error('Empty number token');
    if (!/^[-+]?(\d+(\/\d+)?|\d*\.\d+)$/.test(tok)) {
      throw new Error(`Not a number: "${tok}"`);
    }
    if (tok.includes('/')) {
      const den = tok.split('/')[1];
      if (Number(den) === 0) throw new Error(`Fraction has zero denominator: "${tok}"`);
    }
    return tok;
  }
  function parsePastedBimatrix(text) {
    const norm = text.replace(/\s*,\s*/g, ',').trim();
    const lines = norm.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    if (!lines.length) throw new Error('No data');
    const U1 = [], U2 = [];
    let cols = -1;
    lines.forEach((line, i) => {
      const tokens = line.split(/\s+/).filter(Boolean);
      if (cols < 0) cols = tokens.length;
      if (tokens.length !== cols) throw new Error(`Row ${i+1} has ${tokens.length} pairs but row 1 had ${cols}`);
      const r1 = [], r2 = [];
      for (const tok of tokens) {
        const parts = tok.split(',');
        if (parts.length !== 2) throw new Error(`Pair "${tok}" should be "a,b"`);
        r1.push(parseNumberToken(parts[0]));
        r2.push(parseNumberToken(parts[1]));
      }
      U1.push(r1); U2.push(r2);
    });
    return {U1, U2};
  }
  function parseNumericMatrix(text) {
    const lines = text.replace(/,/g, ' ').split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    if (!lines.length) throw new Error('Empty matrix');
    const M = [];
    let cols = -1;
    lines.forEach((line, i) => {
      const tokens = line.split(/\s+/).filter(Boolean).map(parseNumberToken);
      if (cols < 0) cols = tokens.length;
      if (tokens.length !== cols) throw new Error(`Row ${i+1} has ${tokens.length} entries but row 1 had ${cols}`);
      M.push(tokens);
    });
    return M;
  }
  function parseTwoMatrices(t1, t2) {
    const U1 = parseNumericMatrix(t1);
    const U2 = parseNumericMatrix(t2);
    if (U1.length !== U2.length || U1[0].length !== U2[0].length) {
      throw new Error(`Matrices differ in shape: ${U1.length}x${U1[0].length} vs ${U2.length}x${U2[0].length}`);
    }
    return {U1, U2};
  }


  function cleanLatexNumberToken(raw) {
    let s = String(raw).trim();
    s = s
      .replace(/\\(?:left|right|bigl|bigr|Bigl|Bigr)/g, '')
      .replace(/\$/g, '')
      .replace(/\\[,;:!]/g, '')
      .trim();
    s = s.replace(/([+-]?)\s*\\(?:dfrac|tfrac|frac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}/g,
      (_m, sign, num, den) => `${sign || ''}${num}/${den}`);
    s = s.replace(/[{}]/g, '');
    s = s.replace(/\\/g, '');
    return s.replace(/\s+/g, '');
  }

  function parseLatexPairCell(cell) {
    let s = String(cell)
      .replace(/\$+/g, '')
      .replace(/\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle)\b/g, '')
      .replace(/\\(?:left|right|bigl|bigr|Bigl|Bigr)/g, '')
      .replace(/\\hline|\\cline\{[^}]*\}|\\toprule|\\midrule|\\bottomrule/g, '')
      .replace(/\\phantom\{[^}]*\}/g, '')
      .trim();
    s = s.replace(/^[\s{}]*(?:\(|\[)?\s*/, '').replace(/\s*(?:\)|\])?[\s{}]*$/, '');
    const parts = s.split(/[,;]/);
    if (parts.length !== 2) return null;
    return [parseNumberToken(cleanLatexNumberToken(parts[0])), parseNumberToken(cleanLatexNumberToken(parts[1]))];
  }

  function parseLatexBimatrix(text) {
    let src = String(text).trim();
    if (!src) throw new Error('No LaTeX table pasted.');
    src = src
      .replace(/\r/g, '')
      .replace(/%[^\n]*/g, '')
      .replace(/\\begin\{(?:array|tabular|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix)\}(?:\{[^}]*\})?/g, '')
      .replace(/\\end\{(?:array|tabular|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix)\}/g, '')
      .replace(/\\hline|\\toprule|\\midrule|\\bottomrule/g, '')
      .replace(/\\cline\{[^}]*\}/g, '');
    const rows = src.split(/\\\\/).map(r => r.trim()).filter(Boolean);
    const U1 = [];
    const U2 = [];
    for (const rawRow of rows) {
      const cells = rawRow.split('&').map(c => c.trim()).filter(c => c !== '');
      const pairs = [];
      for (const cell of cells) {
        const pair = parseLatexPairCell(cell);
        if (pair) pairs.push(pair);
      }
      if (!pairs.length) continue;
      U1.push(pairs.map(p => p[0]));
      U2.push(pairs.map(p => p[1]));
    }
    if (!U1.length) {
      throw new Error('Could not find payoff pairs. Use cells like (3,3), (0,5), or (\\frac{1}{2}, 1).');
    }
    const cols = U1[0].length;
    for (let i = 0; i < U1.length; i++) {
      if (U1[i].length !== cols) {
        throw new Error(`LaTeX row ${i + 1} has ${U1[i].length} payoff cells but row 1 has ${cols}.`);
      }
    }
    return {U1, U2};
  }
  function parseFlatPayoffs(text, expectedLen) {
    const tokens = text.replace(/,/g, ' ').split(/\s+/).filter(Boolean).map(parseNumberToken);
    if (tokens.length !== expectedLen) {
      throw new Error(`Expected ${expectedLen} payoffs, got ${tokens.length}`);
    }
    return tokens;
  }

  function textMatrixDimensions(text) {
    const rows = String(text || '').replace(/,/g, ' ').split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    if (!rows.length) return null;
    const first = rows[0].split(/\s+/).filter(Boolean).length;
    return first ? [rows.length, first] : null;
  }

  function pastedBimatrixDimensions(text) {
    const rows = String(text || '').trim().split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    if (!rows.length) return null;
    const first = rows[0].split(/\s+/).filter(Boolean).length;
    return first ? [rows.length, first] : null;
  }

  // ---------- tabs ----------
  function switchTab(name) {
    state.activeTab = name;
    document.querySelectorAll('.tab-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.tab === name);
    });
    document.querySelectorAll('.tab-pane').forEach(p => {
      p.classList.toggle('active', p.dataset.pane === name);
    });
  }

  // ---------- mode ----------
  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll('.mode-toggle button[data-mode]').forEach(b => {
      b.classList.toggle('active', b.dataset.mode === mode);
    });
    const explainer = $('modeExplainer');
    if (explainer) {
      explainer.textContent = mode === 'ordinal'
        ? 'Ordinal payoffs. Finds pure strategy solutions; mixed solvers disabled.'
        : 'Cardinal payoffs. Finds mixed strategy solutions.';
    }
    document.querySelectorAll('.cardinal-only').forEach(e => {
      e.style.display = mode === 'cardinal' ? '' : 'none';
    });
  }

  // ---------- player count ----------
  function setPlayers(kind) {
    // kind === '2' for 2-player, 'n' for n-player
    document.querySelectorAll('#playersToggle button').forEach(b => {
      b.classList.toggle('active', b.dataset.players === kind);
    });
    if (kind === '2') {
      state.players = 2;
      $('playersExplainer').textContent = 'Bimatrix (2-player) input.';
      document.querySelectorAll('.two-player-only').forEach(e => { e.style.display = ''; });
      document.querySelectorAll('.nplayer-only').forEach(e => { e.style.display = 'none'; });
      updatePyfnVisibility();
      switchTab('grid');
    } else {
      const n = Math.max(3, Math.min(6, parseInt($('nPlayers').value, 10) || 3));
      $('nPlayers').value = n;
      state.players = n;
      $('playersExplainer').textContent = `${n}-player game. Nash reports pure equilibria in ordinal mode and 2×2×2 mixed components in cardinal mode. Optimin reports pure and numerical mixed profiles by default.`;
      document.querySelectorAll('.two-player-only').forEach(e => { e.style.display = 'none'; });
      document.querySelectorAll('.nplayer-only').forEach(e => { e.style.display = ''; });
      updatePyfnVisibility();
      switchTab('nplayer');
      if (!state.nplayerInitialized) {
        const defaultPreset = (window.GAME_NPLAYER_PRESETS || []).find(p => p.name === 'Coordination')
          || (window.GAME_NPLAYER_PRESETS || [])[0];
        if (defaultPreset) {
          loadNplayerPreset(defaultPreset);
          scheduleNplayerIdlePreload();
          return;
        }
        state.nplayerInitialized = true;
      }
      // make sure sizes vector matches n
      ensureNplayerSizes(n);
      buildNplayerInputs();
      scheduleNplayerIdlePreload();
    }
  }

  function updatePyfnVisibility() {
    const two = $('pyfnTwoPlayer');
    const many = $('pyfnNPlayer');
    if (!two || !many) return;
    two.style.display = state.players === 2 ? '' : 'none';
    many.style.display = state.players === 2 ? 'none' : '';
  }

  function ensureNplayerSizes(n) {
    const cur = state.nSizes;
    if (cur.length === n) return;
    const next = cur.slice(0, n);
    while (next.length < n) next.push(2);
    state.nSizes = next;
    $('nplayerSizes').value = next.join(',');
    if ($('pyfnSizes')) $('pyfnSizes').value = next.join(',');
  }

  function parseSizeList(text, expectedLen, label) {
    const txt = text.trim();
    const parts = txt.split(/[,\s]+/).filter(Boolean).map(s => parseInt(s, 10));
    if (parts.some(x => !(x >= 1 && Number.isFinite(x)))) {
      throw new Error(`Invalid ${label}: "${txt}"`);
    }
    if (parts.length !== expectedLen) {
      throw new Error(`Expected ${expectedLen} ${label}, got ${parts.length}`);
    }
    return parts;
  }

  function parseSizesInput() {
    return parseSizeList($('nplayerSizes').value, state.players, 'action sizes');
  }

  function parsePyfnSizesInput() {
    return parseSizeList($('pyfnSizes').value, state.players, 'action sizes');
  }

  function nplayerActionLabel(player, action) {
    const labels = state.nActionLabels;
    if (labels?.[player]?.[action] != null) return labels[player][action];
    return `A${player + 1}_${action}`;
  }

  function updateNplayerInputHelp() {
    const help = $('nplayerInputHelp');
    if (!help) return;
    if (state.players === 3) {
      help.textContent = 'For 3-player games, enter payoffs as one matrix per Player 3 action. Rows are Player 1 actions, columns are Player 2 actions, and each cell is (u1, u2, u3).';
    } else {
      help.textContent = 'For 4+ players, enter one flat payoff vector per player. The profile table is row-major over joint action profiles.';
    }
  }

  function nplayerFlatTokens(player) {
    return $(`nFlat_${player}`)?.value.split(/[\s,]+/).filter(Boolean) || [];
  }

  function buildNplayerInputs() {
    const sizes = state.nSizes;
    updateNplayerInputHelp();
    const N = sizes.reduce((a, b) => a * b, 1);
    if (N > MAX_NPLAYER_PROFILES) {
      throw new Error(`N-player input is limited to ${MAX_NPLAYER_PROFILES} joint profiles in the browser. Current sizes create ${N}.`);
    }
    const flatWrap = $('nplayerFlatInputs');
    flatWrap.innerHTML = '';
    flatWrap.classList.toggle('nplayer-flat-hidden', state.players === 3);
    const flatRefs = [];
    for (let p = 0; p < state.players; p++) {
      const ta = el('textarea', {
        rows: '4', id: `nFlat_${p}`,
        placeholder: `length ${N} payoffs for P${p+1} (row-major over (a1,…,an))`,
      });
      // pre-fill zeros
      ta.value = Array(N).fill(0).join(' ');
      const div = el('div', {style: 'flex: 1 1 280px;'}, [
        el('label', {class: 'form-label'}, `Player ${p+1}`),
        ta,
      ]);
      flatWrap.appendChild(div);
      flatRefs.push(ta);
    }
    flatRefs.forEach(ta => ta.addEventListener('input', () => syncFlatToTable()));
    buildProfileTable();
  }

  function joinIndex(profile, sizes) {
    let idx = 0;
    for (let i = 0; i < sizes.length; i++) idx = idx * sizes[i] + profile[i];
    return idx;
  }
  function allProfiles(sizes) {
    const out = [];
    const rec = (i, cur) => {
      if (i === sizes.length) { out.push(cur.slice()); return; }
      for (let v = 0; v < sizes[i]; v++) { cur.push(v); rec(i + 1, cur); cur.pop(); }
    };
    rec(0, []);
    return out;
  }

  function writeNplayerFlatValue(player, idx, value) {
    const flat = $(`nFlat_${player}`);
    const arr = flat.value.split(/[\s,]+/).filter(Boolean);
    while (arr.length <= idx) arr.push('0');
    arr[idx] = value;
    flat.value = arr.join(' ');
  }

  function buildThreePlayerPanels() {
    const wrap = $('nplayerProfileTableWrap');
    wrap.innerHTML = '';
    const sizes = state.nSizes;
    const [rows, cols, panels] = sizes;
    const stack = el('div', {class: 'nplayer-panel-stack'});
    for (let k = 0; k < panels; k++) {
      const panel = el('div', {class: 'nplayer-panel'});
      panel.appendChild(el('p', {class: 'nplayer-panel-title'}, `${nplayerActionLabel(2, k)}:`));
      const table = el('table');
      table.appendChild(el('thead', {}, el('tr', {}, [
        el('th'),
        ...Array.from({length: cols}, (_, j) => el('th', {}, nplayerActionLabel(1, j))),
      ])));
      const tbody = el('tbody');
      for (let i = 0; i < rows; i++) {
        const tr = el('tr');
        tr.appendChild(el('th', {}, nplayerActionLabel(0, i)));
        for (let j = 0; j < cols; j++) {
          const idx = joinIndex([i, j, k], sizes);
          const cell = el('div', {class: 'nplayer-payoff-cell'});
          for (let p = 0; p < 3; p++) {
            const input = el('input', {
              type: 'text',
              value: nplayerFlatTokens(p)[idx] ?? '0',
              'data-prof': String(idx),
              'data-player': String(p),
              oninput: (event) => writeNplayerFlatValue(p, idx, event.target.value),
            });
            cell.appendChild(input);
          }
          tr.appendChild(el('td', {}, cell));
        }
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      panel.appendChild(table);
      stack.appendChild(panel);
    }
    wrap.appendChild(stack);
  }

  function buildFlatProfileTable() {
    const wrap = $('nplayerProfileTableWrap');
    wrap.innerHTML = '';
    const sizes = state.nSizes;
    const profiles = allProfiles(sizes);
    if (profiles.length > MAX_PROFILE_TABLE_ROWS) {
      wrap.appendChild(el('p', {class: 'help'}, `Profile table hidden for ${profiles.length} joint profiles. Edit the flat payoff vectors above.`));
      return;
    }
    const t = el('table', {class: 'profile-table'});
    const thead = el('thead', {}, el('tr', {}, [
      el('th', {}, 'Profile'),
      ...Array.from({length: state.players}, (_, p) => el('th', {}, `u${p+1}`)),
    ]));
    t.appendChild(thead);
    const tb = el('tbody');
    profiles.forEach((prof, idx) => {
      const tr = el('tr');
      tr.appendChild(el('td', {}, '(' + prof.map((a, p) => nplayerActionLabel(p, a)).join(', ') + ')'));
      for (let p = 0; p < state.players; p++) {
        const ta = $(`nFlat_${p}`);
        const tokens = ta.value.split(/[\s,]+/).filter(Boolean);
        const v = tokens[idx] ?? '0';
        const inp = el('input', {
          type: 'text', value: v,
          'data-prof': String(idx), 'data-player': String(p),
          oninput: (e) => writeNplayerFlatValue(p, idx, e.target.value),
        });
        tr.appendChild(el('td', {}, inp));
      }
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    const scroll = el('div', {class: 'profile-table-scroll'}, t);
    wrap.appendChild(scroll);
  }

  function buildProfileTable() {
    updateNplayerInputHelp();
    $('nplayerFlatInputs').classList.toggle('nplayer-flat-hidden', state.players === 3);
    if (state.players === 3) buildThreePlayerPanels();
    else buildFlatProfileTable();
  }

  function syncFlatToTable() {
    const inputs = document.querySelectorAll('#nplayerProfileTableWrap input');
    inputs.forEach(inp => {
      const p = +inp.dataset.player, idx = +inp.dataset.prof;
      const ta = $(`nFlat_${p}`);
      const tokens = ta.value.split(/[\s,]+/).filter(Boolean);
      inp.value = tokens[idx] ?? '0';
    });
  }

  function readNplayerInput() {
    const sizes = parseSizesInput();
    state.nSizes = sizes;
    const N = sizes.reduce((a, b) => a * b, 1);
    if (N > MAX_NPLAYER_PROFILES) {
      throw new Error(`N-player input is limited to ${MAX_NPLAYER_PROFILES} joint profiles in the browser. Current sizes create ${N}.`);
    }
    const payoffs = [];
    for (let p = 0; p < state.players; p++) {
      const ta = $(`nFlat_${p}`);
      payoffs.push(parseFlatPayoffs(ta.value, N));
    }
    return {sizes, payoffs};
  }

  // ---------- presets ----------
  function loadPreset(p) {
    if (state.players !== 2) setPlayers('2');
    switchTab('grid');
    buildGrid(p.U1.length, p.U1[0].length, p.U1, p.U2);
  }

  function loadNplayerPreset(preset) {
    const sizes = preset.action_sizes.slice();
    $('nPlayers').value = sizes.length;
    if (state.players !== sizes.length) setPlayers('n');
    else switchTab('nplayer');
    state.nplayerInitialized = true;
    state.nSizes = sizes;
    state.nActionLabels = preset.actions ? preset.actions.map(actions => actions.slice()) : null;
    $('nplayerSizes').value = sizes.join(',');
    if ($('pyfnSizes')) $('pyfnSizes').value = sizes.join(',');
    buildNplayerInputs();
    preset.flat_payoffs.forEach((values, player) => {
      const target = $(`nFlat_${player}`);
      if (target) target.value = values.join(' ');
    });
    syncFlatToTable();
  }

  function buildPresetChips() {
    const presets = window.GAME_PRESETS || [];
    const targets = [$('presetChips'), $('presetChipsGrid')];
    targets.forEach(target => {
      if (!target) return;
      target.innerHTML = '';
      presets.forEach(p => {
        target.appendChild(el('button', {class: 'chip', onclick: () => loadPreset(p)}, p.name));
      });
    });
  }

  function buildNplayerPresetChips() {
    const presets = window.GAME_NPLAYER_PRESETS || [];
    const target = $('nplayerPresetChips');
    if (!target) return;
    target.innerHTML = '';
    presets.forEach(preset => {
      target.appendChild(el('button', {class: 'chip', onclick: () => loadNplayerPreset(preset)}, preset.name));
    });
  }

  // ---------- collect input ----------
  async function collectInput() {
    const t = state.activeTab;
    if (t === 'grid') return readGrid();
    if (t === 'paste') return parsePastedBimatrix($('pasteInput').value);
    if (t === 'two') return parseTwoMatrices($('m1Input').value, $('m2Input').value);
    if (t === 'latex') return parseLatexBimatrix($('latexInput').value);
    if (t === 'pyfn') {
      await ensurePyReady();
      if (state.players === 2) {
        const rows = parseInt($('pyRows').value, 10);
        const cols = parseInt($('pyCols').value, 10);
        if (!(rows >= 1 && cols >= 1)) throw new Error('Rows and cols must be ≥ 1');
        return await evalPythonFn(rows, cols, $('pyFn1').value, $('pyFn2').value);
      }
      const sizes = parsePyfnSizesInput();
      const total = sizes.reduce((a, b) => a * b, 1);
      if (total > MAX_NPLAYER_PROFILES) {
        throw new Error(`Python-function input is limited to ${MAX_NPLAYER_PROFILES} joint profiles in the browser. Current sizes create ${total}.`);
      }
      state.nSizes = sizes;
      $('nplayerSizes').value = sizes.join(',');
      return await evalNplayerPythonFn(sizes, $('pyFnN').value);
    }
    if (t === 'nplayer') return readNplayerInput();
    if (t === 'preset') throw new Error('Click a preset to load it into the grid first.');
    throw new Error('No input tab active');
  }

  // ---------- Pyodide ----------
  const BASE_SCRIPT_FILES = [
    ['Scripts/optimin_pure.py',           'Scripts/optimin_pure.py'],
    ['Scripts/optimin_mixed_2x2.py',      'Scripts/optimin_mixed_2x2.py'],
    ['Scripts/nash_support_enum.py',      'Scripts/nash_support_enum.py'],
  ];
  const NPLAYER_SCRIPT_FILES = [
    ['Scripts/nash_pure_nperson.py',      'Scripts/nash_pure_nperson.py'],
    ['Scripts/nash_solver_2x2x2.py',      'Scripts/nash_solver_2x2x2.py'],
  ];
  const NUMERICAL_OPTIMIN_FILE = ['Scripts/optimin_numerical_2player.py', 'Scripts/optimin_numerical_2player.py'];
  const NUMERICAL_NPLAYER_OPTIMIN_FILE = ['Scripts/optimin_numerical_nplayer.py', 'Scripts/optimin_numerical_nplayer.py'];
  // The 2x2x2 shim needs the academic source files injected before use.
  const X222_FILES = [
    ['Scripts/2x2x2_Games_Equilibria-main/hyperbola_equal_distance.py', 'hyperbola_equal_distance'],
    ['Scripts/2x2x2_Games_Equilibria-main/modules.py',                  'modules'],
    ['Scripts/2x2x2_Games_Equilibria-main/PartialAlg.py',               'PartialAlg'],
  ];

  async function fetchAllReporting(items, label) {
    const total = items.length;
    let done = 0;
    setStatus('info', `${label} 0/${total}…`);
    const results = await Promise.allSettled(items.map(async ([path]) => {
      const r = await fetch(path);
      if (!r.ok) throw new Error(`${path} → HTTP ${r.status}`);
      const txt = await r.text();
      done += 1;
      setStatus('info', `${label} ${done}/${total}…`);
      return txt;
    }));
    const failures = [];
    const out = {};
    results.forEach((res, i) => {
      const [path, key] = items[i];
      if (res.status === 'fulfilled') out[key] = res.value;
      else failures.push(`${path}: ${res.reason?.message || res.reason}`);
    });
    if (failures.length) {
      throw new Error(`Failed to load ${failures.length} script(s):\n  ${failures.join('\n  ')}\n(Tip: serve the site over HTTP, e.g. \`python3 -m http.server\`. file:// fetch is blocked in some browsers.)`);
    }
    return out;
  }

  async function loadPythonModulesFromSource(sourceMap) {
    const py = state.pyodide;
    py.globals.set('_modsrc', py.toPy(sourceMap));
    await py.runPythonAsync(`
import types, sys
for name, src in _modsrc.items():
    m = types.ModuleType(name)
    m.__name__ = name
    m.__file__ = name
    sys.modules[name] = m
    exec(compile(src, name, 'exec'), m.__dict__)
del _modsrc
`);
  }

  async function ensureScipyReady(label = 'Loading SciPy…') {
    const py = state.pyodide;
    setStatus('info', label);
    await py.loadPackage('scipy');
  }

  async function ensureNumericalOptiminReady() {
    const py = state.pyodide;
    const moduleName = 'Scripts/optimin_numerical_2player.py';
    const loaded = await py.runPythonAsync(`import sys\n${JSON.stringify(moduleName)} in sys.modules`);
    if (loaded === true) return;
    try {
      await ensureScipyReady('Loading SciPy for numerical Optimin…');
    } catch (e) {
      console.warn('SciPy load failed; numerical Optimin will use fallback candidates only.', e);
      setStatus('info', 'SciPy unavailable; loading numerical Optimin fallback…');
    }
    const fetched = await fetchAllReporting([NUMERICAL_OPTIMIN_FILE], 'Loading numerical Optimin solver…');
    await loadPythonModulesFromSource(fetched);
  }

  async function ensureNumericalNplayerOptiminReady() {
    await ensureNplayerCoreReady();
    const py = state.pyodide;
    const moduleName = 'Scripts/optimin_numerical_nplayer.py';
    const loaded = await py.runPythonAsync(`import sys\n${JSON.stringify(moduleName)} in sys.modules`);
    if (loaded === true) return;
    await ensureScipyReady('Loading SciPy for n-player numerical Optimin…');
    const fetched = await fetchAllReporting([NUMERICAL_NPLAYER_OPTIMIN_FILE], 'Loading n-player numerical Optimin solver…');
    await loadPythonModulesFromSource(fetched);
  }

  async function ensurePyReady() {
    if (state.pyReady) return state.pyodide;
    if (state.pyLoadingPromise) return state.pyLoadingPromise;

    state.pyLoadingPromise = (async () => {
      try {
        setStatus('info', 'Loading Python runtime (≈10 MB)…');
        const py = await loadPyodide();
        state.pyodide = py;
        setStatus('info', 'Loading Python packages…');
        await py.loadPackage(['sympy', 'numpy']);

        const fetched = await fetchAllReporting(BASE_SCRIPT_FILES, 'Loading solver scripts…');
        await loadPythonModulesFromSource(fetched);
        await py.runPythonAsync(PY_GLUE);

        state.pyReady = true;
        setStatus('success', 'Python ready ✓');
        setTimeout(clearStatus, 1500);
        return py;
      } catch (e) {
        // Reset so a retry can re-fetch.
        state.pyLoadingPromise = null;
        setStatus('error', `Setup error: ${e.message || e}`);
        throw e;
      }
    })();
    return state.pyLoadingPromise;
  }

  async function ensureNplayerCoreReady() {
    if (state.nplayerCoreReady) return state.pyodide;
    if (state.nplayerCoreLoadingPromise) return state.nplayerCoreLoadingPromise;

    state.nplayerCoreLoadingPromise = (async () => {
      const py = await ensurePyReady();
      try {
        const loaded = await py.runPythonAsync(`
import sys
all(name in sys.modules for name in [
    'Scripts/nash_pure_nperson.py',
    'Scripts/nash_solver_2x2x2.py',
])
`);
        if (!loaded) {
          const fetched = await fetchAllReporting(NPLAYER_SCRIPT_FILES, 'Loading n-player Nash solvers…');
          await loadPythonModulesFromSource(fetched);
        }

        const x222Ready = await py.runPythonAsync(`
import sys
hasattr(sys.modules.get('Scripts/nash_solver_2x2x2.py'), '_2x2x2_SRC')
`);
        if (!x222Ready) {
          const x222 = await fetchAllReporting(X222_FILES, 'Loading 2×2×2 sources…');
          py.globals.set('_x222src', py.toPy(x222));
          await py.runPythonAsync(`
import sys
_solver = sys.modules['Scripts/nash_solver_2x2x2.py']
_solver._2x2x2_SRC = _x222src
del _x222src
`);
        }

        state.nplayerCoreReady = true;
        return py;
      } catch (e) {
        state.nplayerCoreLoadingPromise = null;
        setStatus('error', `N-player setup error: ${e.message || e}`);
        throw e;
      }
    })();
    return state.nplayerCoreLoadingPromise;
  }

  function idlePreloadEnabled() {
    const params = new URLSearchParams(window.location.search);
    const preload = params.get('preload');
    if (preload && /^(0|false|off|no)$/i.test(preload)) return false;
    if (navigator.connection?.saveData) return false;
    return true;
  }

  function scheduleIdlePreload() {
    if (!idlePreloadEnabled()) return;
    const start = () => {
      if (state.pyReady || state.pyLoadingPromise) return;
      ensurePyReady().then(() => {
        const loadNumerical = () => {
          ensureNumericalOptiminReady().catch((e) => {
            console.warn('Idle 2-player numerical Optimin preload failed; Solve will retry on demand.', e);
          });
        };
        if ('requestIdleCallback' in window) {
          window.requestIdleCallback(loadNumerical, {timeout: 10000});
        } else {
          window.setTimeout(loadNumerical, 4000);
        }
      }).catch((e) => {
        console.warn('Idle preload failed; Solve will retry on demand.', e);
      });
    };
    if ('requestIdleCallback' in window) {
      window.requestIdleCallback(start, {timeout: 5000});
    } else {
      window.setTimeout(start, 2500);
    }
  }

  function scheduleNplayerIdlePreload() {
    if (!idlePreloadEnabled() || state.nplayerCorePreloadScheduled) return;
    state.nplayerCorePreloadScheduled = true;
    const start = () => {
      ensureNplayerCoreReady().then(() => {
        const loadNumerical = () => {
          ensureNumericalNplayerOptiminReady().then(() => {
            setStatus('success', 'N-player numerical Optimin ready ✓');
            setTimeout(clearStatus, 1500);
          }).catch((e) => {
            console.warn('Idle n-player numerical Optimin preload failed; Solve will retry on demand.', e);
          });
        };
        if ('requestIdleCallback' in window) {
          window.requestIdleCallback(loadNumerical, {timeout: 10000});
        } else {
          window.setTimeout(loadNumerical, 2500);
        }
      }).catch((e) => {
        state.nplayerCorePreloadScheduled = false;
        console.warn('Idle n-player preload failed; Solve will retry on demand.', e);
      });
    };
    if ('requestIdleCallback' in window) {
      window.requestIdleCallback(start, {timeout: 3000});
    } else {
      window.setTimeout(start, 1000);
    }
  }

  async function evalPythonFn(rows, cols, src1, src2) {
    const py = state.pyodide;
    py.globals.set('_pyfn_src1', src1);
    py.globals.set('_pyfn_src2', src2);
    py.globals.set('_pyfn_rows', rows);
    py.globals.set('_pyfn_cols', cols);
    const out = await py.runPythonAsync(`
from sympy import Min, Max, sign, Rational, Integer, sqrt, Abs, floor, ceiling
_safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max,
    "min": min, "pow": pow, "range": range, "round": round, "sum": sum,
    "tuple": tuple, "zip": zip,
}
sandbox = {
    "__builtins__": _safe_builtins,
    "min": min, "max": max, "abs": abs, "round": round,
    "Min": Min, "Max": Max, "sign": sign, "sqrt": sqrt,
    "Rational": Rational, "Integer": Integer, "Abs": Abs,
    "floor": floor, "ceiling": ceiling, "range": range,
}
exec(_pyfn_src1, sandbox)
exec(_pyfn_src2, sandbox)
if 'h' not in sandbox or not callable(sandbox['h']):
    raise ValueError("Player 1 source must define a callable 'h(i, j)'.")
if 'g' not in sandbox or not callable(sandbox['g']):
    raise ValueError("Player 2 source must define a callable 'g(i, j)'.")
def _coerce(v):
    try:
        from sympy import nsimplify, Rational, Integer
        s = nsimplify(v, rational=True)
        if isinstance(s, (Rational, Integer)):
            num, den = int(s.p), int(s.q) if hasattr(s, 'q') else 1
            return f"{num}/{den}" if den != 1 else f"{num}"
    except Exception:
        pass
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        from fractions import Fraction
        return str(Fraction(v).limit_denominator(10**9))
    return str(v)
U1 = [[_coerce(sandbox['h'](i, j)) for j in range(_pyfn_cols)] for i in range(_pyfn_rows)]
U2 = [[_coerce(sandbox['g'](i, j)) for j in range(_pyfn_cols)] for i in range(_pyfn_rows)]
{"U1": U1, "U2": U2}
`);
    const obj = out.toJs({dict_converter: Object.fromEntries});
    out.destroy?.();
    return {U1: obj.U1, U2: obj.U2};
  }

  async function evalNplayerPythonFn(sizes, src) {
    const py = state.pyodide;
    py.globals.set('_pyfn_n_src', src);
    py.globals.set('_pyfn_n_sizes', py.toPy(sizes));
    const out = await py.runPythonAsync(`
from sympy import Min, Max, sign, Rational, Integer, sqrt, Abs, floor, ceiling
_safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max,
    "min": min, "pow": pow, "range": range, "round": round, "sum": sum,
    "tuple": tuple, "zip": zip,
}
sandbox = {
    "__builtins__": _safe_builtins,
    "min": min, "max": max, "abs": abs, "round": round,
    "Min": Min, "Max": Max, "sign": sign, "sqrt": sqrt,
    "Rational": Rational, "Integer": Integer, "Abs": Abs,
    "floor": floor, "ceiling": ceiling, "range": range,
}
exec(_pyfn_n_src, sandbox)
if 'payoff' not in sandbox or not callable(sandbox['payoff']):
    raise ValueError("N-player source must define a callable 'payoff(player, *actions)'.")
def _coerce(v):
    try:
        from sympy import nsimplify, Rational, Integer
        s = nsimplify(v, rational=True)
        if isinstance(s, (Rational, Integer)):
            num, den = int(s.p), int(s.q) if hasattr(s, 'q') else 1
            return f"{num}/{den}" if den != 1 else f"{num}"
    except Exception:
        pass
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        from fractions import Fraction
        return str(Fraction(v).limit_denominator(10**9))
    return str(v)
sizes = [int(x) for x in _pyfn_n_sizes]
profiles = []
def _rec(i, cur):
    if i == len(sizes):
        profiles.append(tuple(cur))
        return
    for a in range(sizes[i]):
        cur.append(a)
        _rec(i + 1, cur)
        cur.pop()
_rec(0, [])
payoffs = [[] for _ in sizes]
for prof in profiles:
    for player in range(len(sizes)):
        payoffs[player].append(_coerce(sandbox['payoff'](player, *prof)))
{"sizes": sizes, "payoffs": payoffs}
`);
    const obj = out.toJs({dict_converter: Object.fromEntries});
    out.destroy?.();
    return {sizes: obj.sizes, payoffs: obj.payoffs};
  }

  // ---------- Python glue ----------
  const PY_GLUE = `
from fractions import Fraction
from itertools import combinations
import sys, time

_optimin_pure   = sys.modules['Scripts/optimin_pure.py']
_optimin_mixed2 = sys.modules['Scripts/optimin_mixed_2x2.py']
_nash           = sys.modules['Scripts/nash_support_enum.py']

def _to_int_matrix(M):
    out = []
    for row in M:
        rr = []
        for v in row:
            f = Fraction(v) if isinstance(v, str) else Fraction(v)
            if f.denominator != 1:
                raise ValueError(f"Ordinal mode requires integer payoffs (got {v}).")
            rr.append(int(f))
        out.append(rr)
    return out

def _to_frac_matrix(M):
    return [[Fraction(v) if isinstance(v, str) else Fraction(v) for v in row] for row in M]

def _frac_str(x):
    if isinstance(x, Fraction):
        return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)
    return str(x)

def _flat_index(profile, sizes):
    idx = 0
    for action, size in zip(profile, sizes):
        idx = idx * size + action
    return idx

def _iter_profiles(sizes):
    out = []
    def rec(i, cur):
        if i == len(sizes):
            out.append(tuple(cur))
            return
        for a in range(sizes[i]):
            cur.append(a)
            rec(i + 1, cur)
            cur.pop()
    rec(0, [])
    return out

def _expected_nplayer_payoffs(action_sizes, payoffs, strategies):
    sizes = [int(x) for x in action_sizes]
    flat = [[Fraction(v) for v in vec] for vec in payoffs]
    vals = [Fraction(0) for _ in sizes]
    for profile in _iter_profiles(sizes):
        prob = Fraction(1)
        for player, action in enumerate(profile):
            prob *= strategies[player][action]
        if prob == 0:
            continue
        idx = _flat_index(profile, sizes)
        for player in range(len(sizes)):
            vals[player] += prob * flat[player][idx]
    return vals

def _flat_to_tensor(vec, sizes):
    vals = [Fraction(v) for v in vec]
    expected = 1
    for size in sizes:
        expected *= size
    if len(vals) != expected:
        raise ValueError(f"Expected {expected} payoff entries, got {len(vals)}.")
    def rec(depth, offset):
        if depth == len(sizes):
            return vals[offset], offset + 1
        arr = []
        for _ in range(sizes[depth]):
            item, offset = rec(depth + 1, offset)
            arr.append(item)
        return arr, offset
    tensor, _ = rec(0, 0)
    return tensor

def _payoff_tensors(action_sizes, payoffs):
    sizes = [int(x) for x in action_sizes]
    return [_flat_to_tensor(vec, sizes) for vec in payoffs]

def _classify_strategy_profile(strategies):
    pure_count = 0
    for strategy in strategies:
        if any(v == 1 for v in strategy):
            pure_count += 1
    if pure_count == len(strategies):
        return "pure"
    if pure_count == 0:
        return "completely mixed"
    return "partially mixed"

def _point_to_binary_strategies(point):
    return [[Fraction(1) - Fraction(coord), Fraction(coord)] for coord in point]

def _pack_frontier_items(front):
    nodes = []
    for it in sorted(front.items, key=lambda x: tuple(-v for v in x["pi"])):
        nodes.append({
            "strategies": [[_frac_str(v) for v in strategy] for strategy in it["p"]],
            "u": [_frac_str(v) for v in it["u"]],
            "pi": [_frac_str(v) for v in it["pi"]],
            "source": it.get("source", "?"),
        })
    return nodes

# ---------- Optimin: pure (any size) ----------
def run_optimin_pure(U1, U2):
    from sympy import Matrix
    A = _to_int_matrix(U1); B = _to_int_matrix(U2)
    rows, cols = len(A), len(A[0])
    M1 = Matrix(rows, cols, lambda i, j: A[i][j])
    M2 = Matrix(rows, cols, lambda i, j: B[i][j])
    pi1, pi2 = _optimin_pure.performance_function(M1, M2)
    coords = _optimin_pure.optimin(M1, M2, pi1, pi2)
    profiles = []
    for (x, y) in coords:
        i, j = x - 1, y - 1
        profiles.append({
            "row": i + 1, "col": j + 1,
            "u1": str(A[i][j]), "u2": str(B[i][j]),
            "pi1": str(pi1[i*cols + j]), "pi2": str(pi2[i*cols + j]),
        })
    return {"profiles": profiles, "rows": rows, "cols": cols}

# ---------- Optimin: mixed 2x2 ----------
def run_optimin_mixed_2x2(U1, U2):
    A = _to_frac_matrix(U1); B = _to_frac_matrix(U2)
    if len(A) != 2 or len(A[0]) != 2:
        raise ValueError("optimin_mixed_2x2 only handles 2x2 games.")
    res = _optimin_mixed2.solve_2x2_optimin(A, B)
    G = res.game

    def interval_pair(I):
        return I.lo, I.hi

    def component_kind(c):
        if hasattr(_optimin_mixed2, "component_kind"):
            return _optimin_mixed2.component_kind(c)
        x_point = c.x_interval.is_point()
        y_point = c.y_interval.is_point()
        if x_point and y_point: return "point"
        if x_point: return "vertical segment"
        if y_point: return "horizontal segment"
        return "rectangle/strip"

    def profile_at(c, t):
        if hasattr(c, "profile_sample_at_param"):
            return c.profile_sample_at_param(t)
        if c.param == "x": return t, c.y_interval.sample()
        if c.param == "y": return c.x_interval.sample(), t
        return c.x_interval.sample(), c.y_interval.sample()

    points = []
    families = []
    for c in res.components:
        kind = component_kind(c)
        if kind == "point":
            x = c.x_interval.lo; y = c.y_interval.lo
            p1, p2 = c.pi_at_param(c.param_interval.sample())
            points.append({
                "p1_strategy": [_frac_str(x), _frac_str(1 - x)],
                "p2_strategy": [_frac_str(y), _frac_str(1 - y)],
                "u1": _frac_str(G.u1(x, y)), "u2": _frac_str(G.u2(x, y)),
                "pi1": _frac_str(p1), "pi2": _frac_str(p2),
            })
            continue

        if c.param_interval.is_point():
            t_lo = t_hi = c.param_interval.lo
        else:
            t_lo, t_hi = c.param_interval.lo, c.param_interval.hi
        x_lo, y_lo = profile_at(c, t_lo)
        x_hi, y_hi = profile_at(c, t_hi)
        if kind == "rectangle/strip":
            x_lo, x_hi = interval_pair(c.x_interval)
            y_lo, y_hi = interval_pair(c.y_interval)
        pi_lo = c.pi_at_param(t_lo if c.param != "const" else c.param_interval.sample())
        pi_hi = c.pi_at_param(t_hi if c.param != "const" else c.param_interval.sample())
        common = {
            "p1_lo": [_frac_str(x_lo), _frac_str(1 - x_lo)],
            "p1_hi": [_frac_str(x_hi), _frac_str(1 - x_hi)],
            "p2_lo": [_frac_str(y_lo), _frac_str(1 - y_lo)],
            "p2_hi": [_frac_str(y_hi), _frac_str(1 - y_hi)],
            "u_lo": [_frac_str(G.u1(x_lo, y_lo)), _frac_str(G.u2(x_lo, y_lo))],
            "u_hi": [_frac_str(G.u1(x_hi, y_hi)), _frac_str(G.u2(x_hi, y_hi))],
            "pi_lo": [_frac_str(pi_lo[0]), _frac_str(pi_lo[1])],
            "pi_hi": [_frac_str(pi_hi[0]), _frac_str(pi_hi[1])],
            "lo_closed": c.param_interval.lo_closed,
            "hi_closed": c.param_interval.hi_closed,
        }
        if kind == "vertical segment":
            families.append({
                "kind": "vertical",
                "x": _frac_str(c.x_interval.lo),
                "y_lo": _frac_str(y_lo), "y_hi": _frac_str(y_hi),
                **common,
            })
        elif kind == "horizontal segment":
            families.append({
                "kind": "horizontal",
                "y": _frac_str(c.y_interval.lo),
                "x_lo": _frac_str(x_lo), "x_hi": _frac_str(x_hi),
                **common,
            })
        else:
            families.append({
                "kind": "rectangle",
                "x_lo": _frac_str(x_lo), "x_hi": _frac_str(x_hi),
                "y_lo": _frac_str(y_lo), "y_hi": _frac_str(y_hi),
                **common,
            })

    points.sort(key=lambda p: (Fraction(p["pi1"]), Fraction(p["pi2"]), Fraction(p["p1_strategy"][0]), Fraction(p["p2_strategy"][0])))
    return {"points": points, "families": families}

def run_optimin_numerical_2player(U1, U2):
    _num = sys.modules.get('Scripts/optimin_numerical_2player.py')
    if _num is None:
        raise ValueError("optimin_numerical_2player.py has not been loaded.")
    A_frac = _to_frac_matrix(U1)
    B_frac = _to_frac_matrix(U2)
    A = [[float(Fraction(v)) for v in row] for row in U1]
    B = [[float(Fraction(v)) for v in row] for row in U2]
    nash_profiles = []
    try:
        for ne in _nash.find_all_nash(A_frac, B_frac, mixed=True):
            nash_profiles.append((
                [float(v) for v in ne["x"]],
                [float(v) for v in ne["y"]],
            ))
    except Exception:
        nash_profiles = []
    options = _num.SolveOptions(
        weight=(0.5, 0.5),
        method="hybrid",
        seed=12345,
        maxiter=45,
        popsize=8,
        polish_iter=70,
        random_candidates=70,
        support_candidates=70,
        shgo_n=36,
        shgo_iters=1,
        support_searches=4,
        max_support=min(3, max(len(A), len(A[0]))),
        support_maxiter=35,
        polish_top_k=4,
        warm_start_profiles=nash_profiles,
    )
    weights = [(0.85, 0.15), (0.5, 0.5), (0.15, 0.85)]
    result = _num.frontier_sweep(A, B, weights_grid=weights, options=options)
    def fmt_float(x):
        return f"{float(x):.10g}"
    def pack(item):
        return {
            "p1": [fmt_float(v) for v in item["p"]],
            "p2": [fmt_float(v) for v in item["q"]],
            "u1": fmt_float(item["u"][0]),
            "u2": fmt_float(item["u"][1]),
            "pi1": fmt_float(item["pi"][0]),
            "pi2": fmt_float(item["pi"][1]),
            "scalar": fmt_float(item["scalar"]),
            "source": str(item.get("source", "?")),
        }
    frontier = [pack(item) for item in result.get("frontier", [])]
    best = frontier[0] if frontier else (pack(result["best"]) if result.get("best") else None)
    return {
        "best": best,
        "frontier": frontier,
        "engine": "optimin_numerical_2player.py",
        "method": "frontier_sweep",
        "dimension": max(0, len(A) - 1) + max(0, len(A[0]) - 1),
        "elapsed_seconds": fmt_float(result.get("elapsed_seconds", 0)),
        "num_candidates": int(result.get("num_candidates_union", result.get("num_candidates", 0))),
        "num_frontier": int(result.get("num_frontier", 0)),
        "candidate_pareto": True,
    }

# ---------- Nash (bimatrix, support enumeration) ----------
def run_nash(U1, U2, mixed=True):
    A = _to_frac_matrix(U1); B = _to_frac_matrix(U2)
    nes = _nash.find_all_nash(A, B, mixed=mixed)
    out = []
    for ne in nes:
        out.append({
            "kind": ne["kind"],
            "support": [list(ne["support"][0]), list(ne["support"][1])],
            "x": [_frac_str(v) for v in ne["x"]],
            "y": [_frac_str(v) for v in ne["y"]],
            "u1": _frac_str(ne["u1"]),
            "u2": _frac_str(ne["u2"]),
        })
    return {"equilibria": out, "rows": len(A), "cols": len(A[0])}

def run_pure_nash_nplayer(action_sizes, payoffs):
    pure_nash = sys.modules.get('Scripts/nash_pure_nperson.py')
    if pure_nash is None:
        raise ValueError("nash_pure_nperson.py has not been loaded.")
    sizes = [int(x) for x in action_sizes]
    tensors = _payoff_tensors(sizes, payoffs)
    out = []
    for one_indexed_profile, payoff_vector in pure_nash.pure_nash_equilibria(tensors):
        profile = tuple(int(a) - 1 for a in one_indexed_profile)
        strategies = []
        for player, action in enumerate(profile):
            strategies.append([
                _frac_str(Fraction(1) if a == action else Fraction(0))
                for a in range(sizes[player])
            ])
        out.append({
            "type": "pure",
            "profile": [int(a) for a in profile],
            "strategies": strategies,
            "payoffs": [_frac_str(v) for v in payoff_vector],
        })
    return {"equilibria": out, "players": len(sizes), "action_sizes": sizes}

def run_pure_nash_bimatrix(U1, U2):
    A = _to_frac_matrix(U1)
    B = _to_frac_matrix(U2)
    rows, cols = len(A), len(A[0])
    out = []
    for ne in _nash.find_pure_nash(A, B):
        row = ne["support"][0][0]
        col = ne["support"][1][0]
        out.append({
            "type": "pure",
            "profile": [int(row), int(col)],
            "strategies": [
                [_frac_str(v) for v in ne["x"]],
                [_frac_str(v) for v in ne["y"]],
            ],
            "payoffs": [_frac_str(ne["u1"]), _frac_str(ne["u2"])],
        })
    return {"equilibria": out, "players": 2, "action_sizes": [rows, cols]}

def run_ordinal_optimin_nplayer(action_sizes, payoffs):
    sizes = [int(x) for x in action_sizes]
    flat = [[Fraction(v) for v in vec] for vec in payoffs]
    records = _optimin_pure.nplayer_optimin(sizes, flat)
    frontier = []
    for record in records:
        strategies = []
        for player, action in enumerate(record["profile"]):
            strategies.append([
                _frac_str(Fraction(1) if idx == action else Fraction(0))
                for idx in range(sizes[player])
            ])
        frontier.append({
            "strategies": strategies,
            "u": [_frac_str(v) for v in record["u"]],
            "pi": [_frac_str(v) for v in record["pi"]],
            "source": "pure",
        })
    return {
        "frontier": frontier,
        "players": len(sizes),
        "action_sizes": sizes,
        "engine": "optimin_pure.py",
    }

def run_optimin_numerical_nplayer(action_sizes, payoffs, nash_seed_profiles=None):
    _num_n = sys.modules.get('Scripts/optimin_numerical_nplayer.py')
    if _num_n is None:
        raise ValueError("optimin_numerical_nplayer.py has not been loaded.")
    sizes = [int(x) for x in action_sizes]
    tensors = _payoff_tensors(sizes, payoffs)
    tensors_float = []
    def conv(obj):
        if isinstance(obj, list):
            return [conv(x) for x in obj]
        return float(obj)
    for tensor in tensors:
        tensors_float.append(conv(tensor))
    seed_profiles_float = []
    for profile in (nash_seed_profiles or []):
        seed_profiles_float.append([
            [float(Fraction(v)) for v in strategy]
            for strategy in profile
        ])
    m = len(sizes)
    uniform = [1.0 for _ in range(m)]
    weights_grid = [uniform]
    if m <= 4:
        for i in range(m):
            w = [0.15 for _ in range(m)]
            w[i] = 0.7
            weights_grid.append(w)
    total_actions = sum(sizes)
    max_action = max(sizes)
    start_t = time.time()
    result = _num_n.frontier_sweep(
        tensors_float,
        weights_grid=weights_grid,
        seed=12345,
        method="de_powell",
        de_maxiter=25 if total_actions <= 8 else 15,
        de_popsize=6,
        local_maxiter=60,
        local_restarts=3,
        random_starts=8 if total_actions <= 8 else 4,
        pure_seed_cap=500,
        nash_seeds=(m == 3 and max_action <= 2),
        nash_seed_cap=80,
        nash_seed_starts=2,
        max_nash_support_size=min(2, max_action),
        seed_profiles=seed_profiles_float,
        seed_profile_source="nash",
        pareto_verify=False,
        dominance_maxiter=20,
        dominance_popsize=5,
    )
    def fmt_float(x):
        return f"{float(x):.10g}"
    frontier = []
    for item in result.get("frontier", []):
        frontier.append({
            "strategies": [[fmt_float(v) for v in strategy] for strategy in item["profile"]],
            "u": [fmt_float(v) for v in item["expected_payoffs"]],
            "pi": [fmt_float(v) for v in item["performance"]],
            "source": str(item.get("method", "numerical")),
        })
    return {
        "frontier": frontier,
        "engine": "optimin_numerical_nplayer.py",
        "players": m,
        "action_sizes": sizes,
        "method": result.get("method", "frontier_sweep"),
        "num_candidates": int(result.get("num_candidates_union", len(frontier))),
        "num_frontier": int(result.get("num_frontier", len(frontier))),
        "elapsed_seconds": fmt_float(time.time() - start_t),
    }

# ---------- Maximin ----------
def _transpose(M):
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]

def _strategy_fp(strategy):
    return tuple((v.numerator, v.denominator) for v in strategy)

def _solve_maximin_extreme(C):
    """Extreme optimal maximin strategies for an own-action x opponent-action matrix.

    Maximize v subject to sum_a p_a C[a][o] >= v for every opponent action o,
    p_a >= 0, and sum_a p_a = 1. Vertices are obtained by activating k
    inequalities in addition to sum(p)=1, where k is the number of own actions.
    """
    C = _to_frac_matrix(C)
    own = len(C)
    opp = len(C[0])
    constraints = [('opp', o) for o in range(opp)] + [('prob', a) for a in range(own)]
    best_v = None
    best = []
    seen = set()

    for active in combinations(constraints, own):
        rows = [[Fraction(1)] * own + [Fraction(0)]]
        rhs = [Fraction(1)]
        for kind, idx in active:
            if kind == 'opp':
                rows.append([C[a][idx] for a in range(own)] + [Fraction(-1)])
                rhs.append(Fraction(0))
            else:
                row = [Fraction(0)] * own + [Fraction(0)]
                row[idx] = Fraction(1)
                rows.append(row)
                rhs.append(Fraction(0))

        sol = _nash._solve_square_fraction_system(rows, rhs)
        if sol is None:
            continue
        strategy = sol[:own]
        value = sol[own]
        if any(p < 0 for p in strategy) or sum(strategy) != 1:
            continue
        payoffs = [sum(C[a][o] * strategy[a] for a in range(own)) for o in range(opp)]
        if any(payoff < value for payoff in payoffs):
            continue

        if best_v is None or value > best_v:
            best_v = value
            best = []
            seen = set()
        if value == best_v:
            fp = _strategy_fp(strategy)
            if fp not in seen:
                seen.add(fp)
                best.append({"strategy": strategy, "payoffs": payoffs})

    if best_v is None:
        return _solve_maximin_pure(C)
    best.sort(key=lambda item: tuple(item["strategy"]))
    return {"value": best_v, "strategies": best}

def _solve_maximin_pure(C):
    C = _to_frac_matrix(C)
    own = len(C)
    opp = len(C[0])
    guarantees = [min(C[a][o] for o in range(opp)) for a in range(own)]
    value = max(guarantees)
    strategies = []
    for a, g in enumerate(guarantees):
        if g == value:
            strategy = [Fraction(1) if k == a else Fraction(0) for k in range(own)]
            strategies.append({"strategy": strategy, "payoffs": [C[a][o] for o in range(opp)]})
    return {"value": value, "strategies": strategies}

def _pack_maximin(result):
    return {
        "value": _frac_str(result["value"]),
        "strategies": [
            {
                "strategy": [_frac_str(v) for v in item["strategy"]],
                "payoffs": [_frac_str(v) for v in item["payoffs"]],
            }
            for item in result["strategies"]
        ],
    }

def _expected_payoff(M, x, y):
    return sum(x[i] * M[i][j] * y[j] for i in range(len(M)) for j in range(len(M[0])))

def run_maximin(U1, U2, mixed=True):
    A = _to_frac_matrix(U1)
    B = _to_frac_matrix(U2)
    # P1 chooses rows and secures U1 against columns.
    p1 = _solve_maximin_extreme(A) if mixed else _solve_maximin_pure(A)
    # P2 chooses columns. Transpose U2 so P2's own actions are rows in the
    # generic maximin problem, then secure U2 against P1's rows.
    p2_payoffs_by_own_action = _transpose(B)
    p2 = _solve_maximin_extreme(p2_payoffs_by_own_action) if mixed else _solve_maximin_pure(p2_payoffs_by_own_action)
    profiles = []
    for i, s1 in enumerate(p1["strategies"]):
        for j, s2 in enumerate(p2["strategies"]):
            x = s1["strategy"]
            y = s2["strategy"]
            profiles.append({
                "p1": [_frac_str(v) for v in x],
                "p2": [_frac_str(v) for v in y],
                "u1": _frac_str(_expected_payoff(A, x, y)),
                "u2": _frac_str(_expected_payoff(B, x, y)),
                "g1": _frac_str(p1["value"]),
                "g2": _frac_str(p2["value"]),
            })
    return {
        "mode": "mixed" if mixed else "pure",
        "rows": len(A),
        "cols": len(A[0]),
        "p1": _pack_maximin(p1),
        "p2": _pack_maximin(p2),
        "profiles": profiles,
    }

# ---------- 2x2x2 Nash (Jahani & von Stengel 2022) ----------
def run_nash_2x2x2(action_sizes, payoffs):
    # action_sizes must be [2,2,2]; payoffs is 3 lists of 8 ints/strings (row-major (a1,a2,a3)).
    solver_2x2x2 = sys.modules.get('Scripts/nash_solver_2x2x2.py')
    if solver_2x2x2 is None:
        raise ValueError("nash_solver_2x2x2.py has not been loaded.")
    if list(action_sizes) != [2, 2, 2]:
        raise ValueError("nash_solver_2x2x2 only handles 2x2x2 games.")
    flat = [[Fraction(v) for v in vec] for vec in payoffs]
    # Build PartialAlg's normalized 3x4 payoff: pa[p][var1 + 2*var2]
    #   where var1 = (p+1)%3 (next player), var2 = (p-1)%3 (prev player)
    #   pa[p][k] = U_p(p plays 1, others=k) - U_p(p plays 0, others=k)
    def flat_idx(a0, a1, a2):
        return 4*a0 + 2*a1 + a2
    pa = [[0]*4 for _ in range(3)]
    for p in range(3):
        var1 = (p + 1) % 3
        var2 = (p - 1) % 3
        for v1 in range(2):
            for v2 in range(2):
                # build joint actions: own action varies; others are (v1, v2) for (var1, var2)
                acts0 = [0, 0, 0]; acts1 = [0, 0, 0]
                acts0[p] = 0; acts1[p] = 1
                acts0[var1] = v1; acts1[var1] = v1
                acts0[var2] = v2; acts1[var2] = v2
                u1 = flat[p][flat_idx(*acts1)]
                u0 = flat[p][flat_idx(*acts0)]
                pa[p][v1 + 2*v2] = u1 - u0
    res = solver_2x2x2.solve_2x2x2(pa)
    # res values are Fractions; jsonify.
    pure_partial = [[[ _frac_str(c) for c in pt ] for pt in comp] for comp in res["pure_partial"]]
    completely_mixed = [[ _frac_str(c) for c in pt ] for pt in res["completely_mixed"]]
    equilibria = []
    seed_profiles = []

    def pack_point(point, source_type):
        strategies = _point_to_binary_strategies(point)
        pay = _expected_nplayer_payoffs([2, 2, 2], flat, strategies)
        return {
            "kind": "point",
            "type": source_type or _classify_strategy_profile(strategies),
            "strategies": [[_frac_str(v) for v in strategy] for strategy in strategies],
            "payoffs": [_frac_str(v) for v in pay],
        }

    for comp in res["pure_partial"]:
        if len(comp) == 1:
            row = pack_point(comp[0], None)
            equilibria.append(row)
            seed_profiles.append(row["strategies"])
        elif len(comp) >= 2:
            start = _point_to_binary_strategies(comp[0])
            end = _point_to_binary_strategies(comp[1])
            start_pay = _expected_nplayer_payoffs([2, 2, 2], flat, start)
            end_pay = _expected_nplayer_payoffs([2, 2, 2], flat, end)
            equilibria.append({
                "kind": "segment",
                "type": "partially mixed component",
                "start_strategies": [[_frac_str(v) for v in strategy] for strategy in start],
                "end_strategies": [[_frac_str(v) for v in strategy] for strategy in end],
                "start_payoffs": [_frac_str(v) for v in start_pay],
                "end_payoffs": [_frac_str(v) for v in end_pay],
            })
            seed_profiles.append([[_frac_str(v) for v in strategy] for strategy in start])
            seed_profiles.append([[_frac_str(v) for v in strategy] for strategy in end])

    for point in res["completely_mixed"]:
        row = pack_point(point, "completely mixed")
        equilibria.append(row)
        seed_profiles.append(row["strategies"])

    return {
        "pure_partial": pure_partial,
        "completely_mixed": completely_mixed,
        "equilibria": equilibria,
        "seed_profiles": seed_profiles,
    }
`;

  // ---------- callers ----------
  async function callPy(name, ...args) {
    const py = state.pyodide;
    py.globals.set('_call_args', py.toPy(args));
    const out = await py.runPythonAsync(`${name}(*_call_args)`);
    const js = out?.toJs ? out.toJs({dict_converter: Object.fromEntries}) : out;
    out?.destroy?.();
    return js;
  }

  function parseExactNumber(value) {
    if (typeof value === 'number') return value;
    const s = String(value).trim();
    if (/^[-+]?\d+\/[-+]?\d+$/.test(s)) {
      const [n, d] = s.split('/').map(Number);
      return d === 0 ? NaN : n / d;
    }
    if (/^[-+]?((\d+(\.\d+)?)|(\.\d+))([eE][-+]?\d+)?$/.test(s)) return Number(s);
    return NaN;
  }

  function isZeroValue(value) {
    const n = parseExactNumber(value);
    return Number.isFinite(n) ? Math.abs(n) < 1e-12 : String(value) === '0';
  }

  function fmtValue(value) {
    const n = parseExactNumber(value);
    if (!Number.isFinite(n)) return String(value);
    const text = String(value).trim();
    const exactText = typeof value !== 'number' && (/^[-+]?\d+$/.test(text) || /^[-+]?\d+\/[-+]?\d+$/.test(text));
    if (state.resultFormat !== 'decimal' && exactText) return text;
    if (n !== 0 && Math.abs(n) < 0.005) return n < 0 ? '-0.00*' : '0.00*';
    const fixed = n.toFixed(2);
    if (state.resultFormat === 'decimal') return fixed;
    return fixed.replace(/\.?0+$/, '');
  }

  function fmtStrategy(probs, _prefix) {
    return `(${(probs || []).map(p => fmtValue(p)).join(', ')})`;
  }

  function pureStrategyVector(size, oneIndexedAction) {
    const n = Math.max(0, Number(size) || 0);
    const idx = Math.max(0, Math.min(n - 1, (Number(oneIndexedAction) || 1) - 1));
    return Array.from({length: n}, (_, i) => i === idx ? '1' : '0');
  }

  function numericalOptiminRows(data) {
    const rows = (data?.frontier?.length ? data.frontier : [data?.best]).filter(Boolean);
    const isPureStrategy = (strategy) => {
      const vals = (strategy || []).map(parseExactNumber).filter(Number.isFinite);
      return vals.length > 0 && vals.some(v => Math.abs(v - 1) < 1e-8) && vals.every(v => Math.abs(v) < 1e-8 || Math.abs(v - 1) < 1e-8);
    };
    const balancedScore = (row) => {
      const p1 = parseExactNumber(row.pi1);
      const p2 = parseExactNumber(row.pi2);
      return Math.min(Number.isFinite(p1) ? p1 : -Infinity, Number.isFinite(p2) ? p2 : -Infinity);
    };
    const totalScore = (row) => {
      const p1 = parseExactNumber(row.pi1);
      const p2 = parseExactNumber(row.pi2);
      return (Number.isFinite(p1) ? p1 : 0) + (Number.isFinite(p2) ? p2 : 0);
    };
    const extremeGap = (row) => {
      const p1 = parseExactNumber(row.pi1);
      const p2 = parseExactNumber(row.pi2);
      return Math.abs((Number.isFinite(p1) ? p1 : 0) - (Number.isFinite(p2) ? p2 : 0));
    };
    return rows.map((row, idx) => {
      const pure = isPureStrategy(row.p1) && isPureStrategy(row.p2);
      return {row, idx, pure, balanced: balancedScore(row), total: totalScore(row), gap: extremeGap(row)};
    }).sort((a, b) => {
      if (a.pure !== b.pure) return a.pure ? -1 : 1;
      if (!a.pure && b.balanced !== a.balanced) return b.balanced - a.balanced;
      if (!a.pure && a.gap !== b.gap) return a.gap - b.gap;
      if (b.total !== a.total) return b.total - a.total;
      return a.idx - b.idx;
    }).map(item => item.row);
  }

  function nplayerOptiminRows(data) {
    const rows = data?.frontier || [];
    const isPureStrategy = (strategy) => {
      const vals = (strategy || []).map(parseExactNumber).filter(Number.isFinite);
      return vals.length > 0 && vals.some(v => Math.abs(v - 1) < 1e-8) && vals.every(v => Math.abs(v) < 1e-8 || Math.abs(v - 1) < 1e-8);
    };
    const strategiesOf = (row) => row.strategies || [row.p1, row.p2].filter(Boolean);
    const piOf = (row) => row.pi || [row.pi1, row.pi2].filter(value => value !== undefined);
    const balancedScore = (row) => {
      const vals = piOf(row).map(parseExactNumber).filter(Number.isFinite);
      return vals.length ? Math.min(...vals) : -Infinity;
    };
    const totalScore = (row) => piOf(row).map(parseExactNumber).filter(Number.isFinite).reduce((sum, value) => sum + value, 0);
    const extremeGap = (row) => {
      const vals = piOf(row).map(parseExactNumber).filter(Number.isFinite);
      return vals.length ? Math.max(...vals) - Math.min(...vals) : Infinity;
    };
    return rows.map((row, idx) => {
      const strategies = strategiesOf(row);
      const pure = strategies.length > 0 && strategies.every(isPureStrategy);
      return {row, idx, pure, balanced: balancedScore(row), total: totalScore(row), gap: extremeGap(row)};
    }).sort((a, b) => {
      if (a.pure !== b.pure) return a.pure ? -1 : 1;
      if (!a.pure && b.balanced !== a.balanced) return b.balanced - a.balanced;
      if (!a.pure && a.gap !== b.gap) return a.gap - b.gap;
      if (b.total !== a.total) return b.total - a.total;
      return a.idx - b.idx;
    }).map(item => item.row);
  }

  function fmtPair(a, b) {
    return `(${fmtValue(a)}, ${fmtValue(b)})`;
  }

  function fmtStrategyRange(lo, hi, prefix) {
    const a = fmtStrategy(lo, prefix);
    const b = fmtStrategy(hi, prefix);
    return a === b ? a : `${a} to ${b}`;
  }

  function fmtValueRange(lo, hi) {
    const a = fmtValue(lo);
    const b = fmtValue(hi);
    return a === b ? a : `${a} to ${b}`;
  }

  function fmtPairRange(lo, hi) {
    const a = fmtPair(lo[0], lo[1]);
    const b = fmtPair(hi[0], hi[1]);
    return a === b ? a : `${a} to ${b}`;
  }

  function latexEscapeText(value) {
    return String(value ?? '')
      .replaceAll('\\', '\\textbackslash{}')
      .replaceAll('&', '\\&')
      .replaceAll('%', '\\%')
      .replaceAll('$', '\\$')
      .replaceAll('#', '\\#')
      .replaceAll('_', '\\_')
      .replaceAll('{', '\\{')
      .replaceAll('}', '\\}')
      .replaceAll('~', '\\textasciitilde{}')
      .replaceAll('^', '\\textasciicircum{}');
  }

  function latexText(value) {
    return `\\text{${latexEscapeText(value)}}`;
  }

  function latexNumber(value) {
    const text = String(value ?? '').trim();
    const match = text.match(/^([-+]?)(\d+)\/(\d+)$/);
    const n = parseExactNumber(text);
    if (match && state.resultFormat !== 'decimal') return `${match[1] === '-' ? '-' : ''}\\frac{${match[2]}}{${match[3]}}`;
    if (Number.isFinite(n)) {
      if (state.resultFormat !== 'decimal' && /^[-+]?\d+$/.test(text)) return latexEscapeText(text);
      if (n !== 0 && Math.abs(n) < 0.005) return n < 0 ? '-0.00*' : '0.00*';
      const fixed = n.toFixed(2);
      return latexEscapeText(state.resultFormat === 'decimal' ? fixed : fixed.replace(/\.?0+$/, ''));
    }
    return latexEscapeText(text);
  }

  function latexTuple(values) {
    return `(${(values || []).map(latexNumber).join(', ')})`;
  }

  function latexArray(lines) {
    return `\\[\n${lines.join('\n')}\n\\]`;
  }

  function latexStrategy(probs, _prefix) {
    return latexTuple(probs || []);
  }

  function latexStrategyRange(lo, hi, prefix) {
    const a = latexStrategy(lo, prefix);
    const b = latexStrategy(hi, prefix);
    return a === b ? a : `${a}\\text{ to }${b}`;
  }

  function latexValueRange(lo, hi) {
    const a = latexNumber(lo);
    const b = latexNumber(hi);
    return a === b ? a : `${a}\\text{ to }${b}`;
  }

  function latexPairRange(lo, hi) {
    const a = latexTuple(lo);
    const b = latexTuple(hi);
    return a === b ? a : `${a}\\text{ to }${b}`;
  }

  function latexDimension(input, players) {
    if (players === 2) return `${input.U1.length}\\times${input.U1[0].length}`;
    return input.sizes.join('\\times');
  }

  function naturalJoin(items) {
    if (!items.length) return 'Game solver results';
    if (items.length === 1) return items[0];
    if (items.length === 2) return `${items[0]} and ${items[1]}`;
    return `${items.slice(0, -1).join(', ')}, and ${items[items.length - 1]}`;
  }

  function latexTwoPlayerGame(U1, U2) {
    const rows = U1.length;
    const cols = U1[0].length;
    const lines = [
      `\\begin{array}{r|${'c'.repeat(cols)}}`,
      ` & ${Array.from({length: cols}, (_, j) => `c_${j + 1}`).join(' & ')} \\\\ \\hline`,
    ];
    for (let i = 0; i < rows; i++) {
      const cells = Array.from({length: cols}, (_, j) => latexTuple([U1[i][j], U2[i][j]]));
      lines.push(`r_${i + 1} & ${cells.join(' & ')} \\\\`);
    }
    lines.push('\\end{array}');
    return latexArray(lines);
  }

  function latexNPlayerGame(sizes, payoffs) {
    if (sizes.length === 3) {
      const lines = [];
      for (let k = 0; k < sizes[2]; k++) {
        lines.push(`${latexText(nplayerActionLabel(2, k))}:`);
        lines.push('\\qquad');
        lines.push(`\\begin{array}{c|${'c'.repeat(sizes[1])}}`);
        lines.push(` & ${Array.from({length: sizes[1]}, (_, j) => latexText(nplayerActionLabel(1, j))).join(' & ')} \\\\ \\hline`);
        for (let i = 0; i < sizes[0]; i++) {
          const cells = [];
          for (let j = 0; j < sizes[1]; j++) {
            const idx = joinIndex([i, j, k], sizes);
            cells.push(latexTuple(payoffs.map(vec => vec[idx])));
          }
          lines.push(`${latexText(nplayerActionLabel(0, i))} & ${cells.join(' & ')} \\\\`);
        }
        lines.push('\\end{array}');
        if (k < sizes[2] - 1) lines.push('\\\\[1em]');
      }
      return latexArray(lines);
    }

    const profiles = allProfiles(sizes);
    const lines = [
      `\\begin{array}{c|${'c'.repeat(sizes.length)}}`,
      `${latexText('Profile')} & ${sizes.map((_, i) => `u_${i + 1}`).join(' & ')} \\\\ \\hline`,
    ];
    profiles.forEach(profile => {
      const idx = joinIndex(profile, sizes);
      const labels = profile.map((action, player) => latexText(nplayerActionLabel(player, action))).join(', ');
      const values = payoffs.map(vec => latexNumber(vec[idx]));
      lines.push(`(${labels}) & ${values.join(' & ')} \\\\`);
    });
    lines.push('\\end{array}');
    return latexArray(lines);
  }

  function latexGame(input, players) {
    if (players === 2) return latexTwoPlayerGame(input.U1, input.U2);
    return latexNPlayerGame(input.sizes, input.payoffs);
  }

  function latexJobName(job) {
    if (job.renderer === renderNash) return 'Nash equilibrium';
    if (job.renderer === renderOptiminNumerical) return 'Numerical Optimin';
    if (job.renderer === renderOptiminNumericalNplayer) return 'Numerical Optimin';
    if (job.renderer === renderOptiminPure || job.renderer === renderOptiminMixed2) return 'Optimin';
    if (job.renderer === renderMaximin) return 'Maximin';
    if (job.renderer === renderNash2x2x2) return 'Nash equilibrium';
    if (job.renderer === renderPureNashNplayer) return 'Nash equilibrium';
    if (job.renderer === renderOrdinalOptiminNplayer) return 'Ordinal Optimin';
    return job.data?.name || 'Solver result';
  }

  function latexNash(data) {
    const out = ['\\subsection{Nash equilibrium}'];
    if (!data.equilibria?.length) {
      out.push('No Nash equilibria were found.');
      return out.join('\n\n');
    }
    const lines = [
      '\\begin{array}{c|c|c|c|cc}',
      `\\# & ${latexText('Type')} & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & u_1 & u_2 \\\\ \\hline`,
    ];
    data.equilibria.forEach((ne, k) => {
      lines.push(`${k + 1} & ${latexText(ne.kind)} & ${latexStrategy(ne.x, 'r')} & ${latexStrategy(ne.y, 'c')} & ${latexNumber(ne.u1)} & ${latexNumber(ne.u2)} \\\\`);
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    return out.join('\n\n');
  }

  function latexOptiminPure(data) {
    const out = ['\\subsection{Optimin}'];
    out.push('Here $u_i$ is player $i$\'s payoff, and $\\pi_i$ is the payoff player $i$ guarantees under any unilateral and profitable deviation by others from the Optimin. All values are rounded up. 0.00* signifies a non-zero value close to 0.');
    if (!data.profiles?.length) {
      out.push('No pure Optimin profiles were found.');
      return out.join('\n\n');
    }
    const lines = [
      '\\begin{array}{c|c|c|rrrr}',
      `\\# & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & u_1 & u_2 & \\pi_1 & \\pi_2 \\\\ \\hline`,
    ];
    data.profiles.forEach((p, k) => {
      lines.push(`${k + 1} & ${latexStrategy(pureStrategyVector(data.rows, p.row), 'r')} & ${latexStrategy(pureStrategyVector(data.cols, p.col), 'c')} & ${latexNumber(p.u1)} & ${latexNumber(p.u2)} & ${latexNumber(p.pi1)} & ${latexNumber(p.pi2)} \\\\`);
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    return out.join('\n\n');
  }

  function latexOptiminMixed2(data) {
    const out = ['\\subsection{Optimin}'];
    out.push('Here $u_i$ is player $i$\'s payoff, and $\\pi_i$ is the payoff player $i$ guarantees under any unilateral and profitable deviation by others from the Optimin. All values are rounded up. 0.00* signifies a non-zero value close to 0.');
    if (data.points?.length) {
      const lines = [
        '\\begin{array}{c|c|c|rrrr}',
        `\\# & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & u_1 & u_2 & \\pi_1 & \\pi_2 \\\\ \\hline`,
      ];
      data.points.forEach((p, k) => {
        lines.push(`${k + 1} & ${latexStrategy(p.p1_strategy, 'r')} & ${latexStrategy(p.p2_strategy, 'c')} & ${latexNumber(p.u1)} & ${latexNumber(p.u2)} & ${latexNumber(p.pi1)} & ${latexNumber(p.pi2)} \\\\`);
      });
      lines.push('\\end{array}');
      out.push(latexArray(lines));
    }
    if (data.families?.length) {
      const lines = [
        '\\begin{array}{c|c|c|c|c|c}',
        `\\# & ${latexText('Family')} & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & (u_1,u_2) & (\\pi_1,\\pi_2) \\\\ \\hline`,
      ];
      data.families.forEach((f, k) => {
        const lb = f.lo_closed ? '[' : '(';
        const rb = f.hi_closed ? ']' : ')';
        const family = f.kind === 'vertical'
          ? `x=${latexNumber(f.x)}, y\\in ${lb}${latexNumber(f.y_lo)},${latexNumber(f.y_hi)}${rb}`
          : f.kind === 'horizontal'
            ? `y=${latexNumber(f.y)}, x\\in ${lb}${latexNumber(f.x_lo)},${latexNumber(f.x_hi)}${rb}`
            : `x\\in ${lb}${latexNumber(f.x_lo)},${latexNumber(f.x_hi)}${rb}, y\\in ${lb}${latexNumber(f.y_lo)},${latexNumber(f.y_hi)}${rb}`;
        lines.push(`${k + 1} & ${family} & ${latexStrategyRange(f.p1_lo, f.p1_hi, 'r')} & ${latexStrategyRange(f.p2_lo, f.p2_hi, 'c')} & ${latexPairRange(f.u_lo, f.u_hi)} & ${latexPairRange(f.pi_lo, f.pi_hi)} \\\\`);
      });
      lines.push('\\end{array}');
      out.push(latexArray(lines));
    }
    if (!data.points?.length && !data.families?.length) out.push('No mixed Optimin profiles were found.');
    return out.join('\n\n');
  }

  function latexOptiminNumerical(data) {
    const out = ['\\subsection{Numerical Optimin}'];
    out.push(`Evaluated ${latexNumber(data.num_candidates)} candidates in ${latexNumber(data.elapsed_seconds)} seconds; candidate frontier size ${latexNumber(data.num_frontier)}.`);
    const rows = numericalOptiminRows(data);
    const lines = [
      '\\begin{array}{c|c|c|c|c|c|c}',
      `\\# & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & u_1 & u_2 & \\pi_1 & \\pi_2 \\\\ \\hline`,
    ];
    rows.slice(0, 20).forEach((row, idx) => {
      lines.push([
        String(idx + 1),
        latexText(fmtStrategy(row.p1)),
        latexText(fmtStrategy(row.p2)),
        latexNumber(row.u1),
        latexNumber(row.u2),
        latexNumber(row.pi1),
        latexNumber(row.pi2),
      ].join(' & ') + ' \\\\');
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    out.push('Here $u_i$ is player $i$\'s payoff, and $\\pi_i$ is the payoff player $i$ guarantees under any unilateral and profitable deviation by others from the Optimin. All values are rounded up. 0.00* signifies a non-zero value close to 0.');
    out.push('This solver finds mixed optimins via numerical approximation. However, the reported performance values $\\pi_i$ are exact and therefore constitute lower bounds for the corresponding true optimins; i.e., these values cannot Pareto dominate any true optimin. Note also that no optimin can be Pareto dominated by a Nash equilibrium, and that for every Nash equilibrium there exists an optimin in which every player receives a weakly higher payoff.');
    return out.join('\n\n');
  }

  function latexOptiminNumericalNplayer(data) {
    const out = ['\\subsection{Numerical Optimin}'];
    const playerCount = data.players || data.action_sizes.length;
    out.push(`Evaluated ${latexNumber(data.num_candidates)} candidates in ${latexNumber(data.elapsed_seconds)} seconds; candidate frontier size ${latexNumber(data.num_frontier)}.`);
    const rows = nplayerOptiminRows(data);
    if (!rows.length) {
      out.push('No numerical Optimin frontier points were found.');
      return out.join('\n\n');
    }
    const strategyHeader = Array.from({length: playerCount}, (_, p) => latexText(`P${p + 1} strategy`)).join(' & ');
    const uHeader = Array.from({length: playerCount}, (_, p) => `u_${p + 1}`).join(' & ');
    const piHeader = Array.from({length: playerCount}, (_, p) => `\\pi_${p + 1}`).join(' & ');
    const lines = [
      `\\begin{array}{c|${Array(playerCount).fill('c').join('')}|${Array(playerCount * 2).fill('r').join('')}}`,
      `\\# & ${strategyHeader} & ${uHeader} & ${piHeader} \\\\ \\hline`,
    ];
    rows.slice(0, 30).forEach((row, idx) => {
      const strategies = row.strategies || [];
      const u = row.u || [];
      const pi = row.pi || [];
      lines.push(`${idx + 1} & ${strategies.map(strategy => latexStrategy(strategy)).join(' & ')} & ${u.map(latexNumber).join(' & ')} & ${pi.map(latexNumber).join(' & ')} \\\\`);
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    out.push('Here $u_i$ is player $i$\'s payoff, and $\\pi_i$ is the payoff player $i$ guarantees under any unilateral and profitable deviation by others from the Optimin. All values are rounded up. 0.00* signifies a non-zero value close to 0.');
    out.push('This solver finds mixed optimins via numerical approximation. However, the reported performance values $\\pi_i$ are exact and therefore constitute lower bounds for the corresponding true optimins; i.e., these values cannot Pareto dominate any true optimin. Note also that no optimin can be Pareto dominated by a Nash equilibrium, and that for every Nash equilibrium there exists an optimin in which every player receives a weakly higher payoff.');
    return out.join('\n\n');
  }

  function latexMaximin(data) {
    const out = ['\\subsection{Maximin}'];
    out.push('Here $u_1$ and $u_2$ are player 1\'s and player 2\'s expected payoffs when they play their maximin strategies.');
    const lines = [
      '\\begin{array}{c|c|c|rrrr}',
      `\\# & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & u_1 & u_2 & ${latexText('P1 guaranteed')} & ${latexText('P2 guaranteed')} \\\\ \\hline`,
    ];
    (data.profiles || []).forEach((profile, idx) => {
      lines.push(`${idx + 1} & ${latexStrategy(profile.p1, 'r')} & ${latexStrategy(profile.p2, 'c')} & ${latexNumber(profile.u1)} & ${latexNumber(profile.u2)} & ${latexNumber(profile.g1)} & ${latexNumber(profile.g2)} \\\\`);
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    return out.join('\n\n');
  }

  function latexNash2x2x2(data) {
    const out = ['\\subsection{Nash equilibrium}'];
    const rows = data.equilibria || [];
    if (!rows.length) {
      out.push('No Nash equilibria were found.');
    } else {
      const lines = [
        '\\begin{array}{c|c|ccc|rrr}',
        `\\# & ${latexText('Type')} & ${latexText('P1 strategy')} & ${latexText('P2 strategy')} & ${latexText('P3 strategy')} & u_1 & u_2 & u_3 \\\\ \\hline`,
      ];
      rows.forEach((row, idx) => {
        const strategies = row.kind === 'segment'
          ? row.start_strategies.map((strategy, p) => latexStrategyRange(strategy, row.end_strategies[p]))
          : row.strategies.map(strategy => latexStrategy(strategy));
        const payoffs = row.kind === 'segment'
          ? row.start_payoffs.map((value, p) => latexValueRange(value, row.end_payoffs[p]))
          : row.payoffs.map(value => latexNumber(value));
        lines.push(`${idx + 1} & ${latexText(row.type)} & ${strategies.join(' & ')} & ${payoffs.join(' & ')} \\\\`);
      });
      lines.push('\\end{array}');
      out.push(latexArray(lines));
    }
    return out.join('\n\n');
  }

  function latexPureNashNplayer(data) {
    const out = ['\\subsection{Nash equilibrium}'];
    const rows = data.equilibria || [];
    const playerCount = data.players || data.action_sizes.length;
    if (!rows.length) {
      out.push('No pure Nash equilibria were found.');
      return out.join('\n\n');
    }
    const strategyHeader = Array.from({length: playerCount}, (_, p) => latexText(`P${p + 1} strategy`)).join(' & ');
    const uHeader = Array.from({length: playerCount}, (_, p) => `u_${p + 1}`).join(' & ');
    const lines = [
      `\\begin{array}{c|c|${Array(playerCount).fill('c').join('')}|${Array(playerCount).fill('r').join('')}}`,
      `\\# & ${latexText('Type')} & ${strategyHeader} & ${uHeader} \\\\ \\hline`,
    ];
    rows.forEach((row, idx) => {
      lines.push(`${idx + 1} & ${latexText(row.type || 'pure')} & ${row.strategies.map(strategy => latexStrategy(strategy)).join(' & ')} & ${row.payoffs.map(latexNumber).join(' & ')} \\\\`);
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    return out.join('\n\n');
  }

  function latexOrdinalOptiminNplayer(data) {
    const out = ['\\subsection{Ordinal Optimin}'];
    out.push('Finds optimins restricted to the pure strategies only. These are not necessarily optimins in the mixed extension of the game.');
    const rows = data.frontier || [];
    const playerCount = data.players || data.action_sizes.length;
    if (!rows.length) {
      out.push('No pure Optimin profiles were found.');
      return out.join('\n\n');
    }
    const strategyHeader = Array.from({length: playerCount}, (_, p) => latexText(`P${p + 1} strategy`)).join(' & ');
    const uHeader = Array.from({length: playerCount}, (_, p) => `u_${p + 1}`).join(' & ');
    const piHeader = Array.from({length: playerCount}, (_, p) => `\\pi_${p + 1}`).join(' & ');
    const lines = [
      `\\begin{array}{c|${Array(playerCount).fill('c').join('')}|${Array(playerCount * 2).fill('r').join('')}|c}`,
      `\\# & ${strategyHeader} & ${uHeader} & ${piHeader} & ${latexText('Source')} \\\\ \\hline`,
    ];
    rows.forEach((row, idx) => {
      lines.push(`${idx + 1} & ${row.strategies.map(strategy => latexStrategy(strategy)).join(' & ')} & ${row.u.map(latexNumber).join(' & ')} & ${row.pi.map(latexNumber).join(' & ')} & ${latexText(row.source || 'pure')} \\\\`);
    });
    lines.push('\\end{array}');
    out.push(latexArray(lines));
    return out.join('\n\n');
  }

  function latexPlaceholder(data) {
    return `\\subsection{${latexEscapeText(data.name || 'Solver result')}}\n${latexEscapeText(data.msg || '')}`;
  }

  function latexForJob(job) {
    if (job.renderer === renderNash) return latexNash(job.data);
    if (job.renderer === renderOptiminPure) return latexOptiminPure(job.data);
    if (job.renderer === renderOptiminMixed2) return latexOptiminMixed2(job.data);
    if (job.renderer === renderOptiminNumerical) return latexOptiminNumerical(job.data);
    if (job.renderer === renderOptiminNumericalNplayer) return latexOptiminNumericalNplayer(job.data);
    if (job.renderer === renderMaximin) return latexMaximin(job.data);
    if (job.renderer === renderNash2x2x2) return latexNash2x2x2(job.data);
    if (job.renderer === renderPureNashNplayer) return latexPureNashNplayer(job.data);
    if (job.renderer === renderOrdinalOptiminNplayer) return latexOrdinalOptiminNplayer(job.data);
    return latexPlaceholder(job.data || {});
  }

  const LATEX_PREAMBLE = String.raw`\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{xurl}

\begin{document}`;

const LATEX_BIBLIOGRAPHY = String.raw`\begin{thebibliography}{9}
	
	\bibitem{avis2010}
	Avis, David, Rosenberg, Gabriel D, Savani, Rahul, and Von Stengel, Bernhard.
	\newblock Enumeration of Nash equilibria for two-player games.
	\newblock \emph{Economic theory}, 42(1):9--37, 2010.
	\newblock Online solver available at \url{http://banach.lse.ac.uk}.
	
	\bibitem{ismail2025}
	Ismail, Mehmet S.
	\newblock Super-Nash Performance.
	\newblock \emph{International Economic Review}, 66(4):1487--1503, 2025.
	
	\bibitem{jahani2022}
	Jahani, Sahar, and von Stengel, Bernhard
	\newblock Automated equilibrium analysis of 2$\times$ 2$\times$ 2 games.
	\newblock In \emph{International Symposium on Algorithmic Game Theory}, pp.~223--237.
	
	\bibitem{nash1951}
	Nash, John F.
	\newblock Non-Cooperative Games.
	\newblock \emph{Annals of Mathematics}, 54(2):286--295, 1951.
	
	\bibitem{seven2026}
	Seven, Mehmet Mars.
	\newblock Game Solvers.
	\newblock GitHub repository, 2026.
	\newblock \url{https://github.com/mehmetmars7/Game-Solvers}.
	
\end{thebibliography}`;

  const FIXED_BIBTEX = String.raw`@article{avis2010,
	title={Enumeration of Nash equilibria for two-player games},
	author={Avis, David and Rosenberg, Gabriel D and Savani, Rahul and Von Stengel, Bernhard},
	journal={Economic theory},
	volume={42},
	number={1},
	pages={9--37},
	year={2010},
	publisher={Springer}
}

@article{ismail2025,
	title={Super-Nash Performance},
	author={Ismail, Mehmet S},
	journal={International Economic Review},
	volume={66},
	number={4},
	pages={1487--1503},
	year={2025},
	publisher={Wiley Online Library}
}

@inproceedings{jahani2022,
	title={Automated equilibrium analysis of 2$\times$ 2$\times$ 2 games},
	author={Jahani, Sahar and von Stengel, Bernhard},
	booktitle={International Symposium on Algorithmic Game Theory},
	pages={223--237},
	year={2022},
	organization={Springer}
}

@article{nash1951,
	jstor_articletype = {research-article},
	title = {Non-Cooperative Games},
	author = {Nash, John F.},
	journal = {Annals of Mathematics},
	volume = {54},
	number = {2},
	series = {Second Series},
	jstor_formatteddate = {Sep., 1951},
	pages = {286-295},
	url = {http://www.jstor.org/stable/1969529},
	year = {1951},
}

@software{seven2026,
	author  = {Seven, Mehmet Mars},
	title   = {Game Solvers},
	year    = {2026},
	url     = {https://github.com/mehmetmars7/Game-Solvers},
	note    = {GitHub repository}
}`;

  async function currentInputForLatex() {
    if (state.lastSolvedInput) {
      return {input: state.lastSolvedInput, players: state.lastSolvedPlayers};
    }
    const input = await collectInput();
    return {input, players: state.players};
  }

  async function buildLatexExport() {
    const {input, players} = await currentInputForLatex();
    const jobs = state.lastRenderJobs || [];
    const names = jobs.map(latexJobName);
    const body = [
      `\\section{${naturalJoin(names)} in a $${latexDimension(input, players)}$ game}`,
      '\\subsection{Game}',
      latexGame(input, players),
    ];
    if (jobs.length) jobs.forEach(job => body.push(latexForJob(job)));
    else body.push('No solution output has been generated yet.');
    return [
      LATEX_PREAMBLE,
      ...body,
      LATEX_BIBLIOGRAPHY,
      '\\end{document}',
    ].join('\n\n');
  }

  async function exportLatex() {
    try {
      if (!$('latexExportPanel').hidden && state.exportPanelMode === 'latex') {
        $('latexExportPanel').hidden = true;
        state.exportPanelMode = null;
        return;
      }
      $('latexExportOutput').value = await buildLatexExport();
      $('latexExportPanel').hidden = false;
      state.exportPanelMode = 'latex';
    } catch (e) {
      console.error(e);
      setStatus('error', `LaTeX export error: ${e.message || e}`);
    }
  }

  function exportBibtex() {
    if (!$('latexExportPanel').hidden && state.exportPanelMode === 'bib') {
      $('latexExportPanel').hidden = true;
      state.exportPanelMode = null;
      return;
    }
    $('latexExportOutput').value = FIXED_BIBTEX;
    $('latexExportPanel').hidden = false;
    state.exportPanelMode = 'bib';
  }

  async function copyLatexExport() {
    const text = $('latexExportOutput').value;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setStatus('success', 'LaTeX copied to clipboard.');
      setTimeout(clearStatus, 1200);
    } catch {
      $('latexExportOutput').focus();
      $('latexExportOutput').select();
      setStatus('info', 'LaTeX selected. Use your browser copy command.');
    }
  }

  function renderResultJobs(jobs) {
    const out = $('results');
    out.innerHTML = '';
    jobs.forEach(job => job.renderer(out, job.data));
    state.lastRenderJobs = jobs;
  }

  function setResultFormat(format) {
    state.resultFormat = format;
    document.querySelectorAll('[data-result-format]').forEach(button => {
      button.classList.toggle('active', button.dataset.resultFormat === format);
    });
    if (state.lastRenderJobs) renderResultJobs(state.lastRenderJobs);
  }

  // ---------- result rendering ----------
  function renderOptiminPure(container, data) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [
      'Optimin (pure strategies)',
      el('span', {class: 'tag'}, `${data.rows}×${data.cols}`),
    ]));
    if (!data.profiles.length) {
      card.appendChild(el('p', {class: 'muted'}, 'No optimin profiles found.'));
    } else {
      const table = el('table');
      table.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        el('th', {}, 'P1 strategy'),
        el('th', {}, 'P2 strategy'),
        el('th', {class: 'numeric'}, 'u₁'),
        el('th', {class: 'numeric'}, 'u₂'),
        el('th', {class: 'numeric'}, 'π₁'),
        el('th', {class: 'numeric'}, 'π₂'),
      ])));
      const tbody = el('tbody');
      data.profiles.forEach((p, k) => {
        tbody.appendChild(el('tr', {}, [
          el('td', {}, String(k+1)),
          el('td', {}, fmtStrategy(pureStrategyVector(data.rows, p.row), 'r')),
          el('td', {}, fmtStrategy(pureStrategyVector(data.cols, p.col), 'c')),
          el('td', {class: 'numeric'}, fmtValue(p.u1)),
          el('td', {class: 'numeric'}, fmtValue(p.u2)),
          el('td', {class: 'numeric'}, fmtValue(p.pi1)),
          el('td', {class: 'numeric'}, fmtValue(p.pi2)),
        ]));
      });
      table.appendChild(tbody);
      card.appendChild(table);
    }
    appendOptiminExplanation(card);
    container.appendChild(card);
  }

  function appendOptiminExplanation(card) {
    card.appendChild(el('p', {class: 'muted'}, 'Here uᵢ is player i’s payoff, and πᵢ is the payoff player i guarantees under any unilateral and profitable deviation by others from the Optimin. All values are rounded up. 0.00* signifies a non-zero value close to 0.'));
  }

  function appendNumericalOptiminNote(card) {
    card.appendChild(el('p', {class: 'muted'}, 'This solver finds mixed optimins via numerical approximation. However, the reported performance values πᵢ are exact and therefore constitute lower bounds for the corresponding true optimins; i.e., these values cannot Pareto dominate any true optimin. Note also that no optimin can be Pareto dominated by a Nash equilibrium, and that for every Nash equilibrium there exists an optimin in which every player receives a weakly higher payoff.'));
  }

  function renderOptiminMixed2(container, data) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [
      'Optimin (mixed, exact 2×2)',
      el('span', {class: 'tag'}, 'optimin_mixed_2x2.py'),
    ]));
    card.appendChild(el('p', {class: 'muted'}, `Discrete profiles: ${data.points.length} • Continuous families: ${data.families.length}`));
    if (data.points.length) {
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        el('th', {}, 'P1 strategy'),
        el('th', {}, 'P2 strategy'),
        el('th', {class: 'numeric'}, 'u₁'),
        el('th', {class: 'numeric'}, 'u₂'),
        el('th', {class: 'numeric'}, 'π₁'),
        el('th', {class: 'numeric'}, 'π₂'),
      ])));
      const tb = el('tbody');
      data.points.forEach((p, k) => {
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(k+1)),
          el('td', {}, fmtStrategy(p.p1_strategy, 'r')),
          el('td', {}, fmtStrategy(p.p2_strategy, 'c')),
          el('td', {class: 'numeric'}, fmtValue(p.u1)),
          el('td', {class: 'numeric'}, fmtValue(p.u2)),
          el('td', {class: 'numeric'}, fmtValue(p.pi1)),
          el('td', {class: 'numeric'}, fmtValue(p.pi2)),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
    }
    if (data.families.length) {
      card.appendChild(el('h4', {style: 'margin-top:12px;'}, 'Continuous families'));
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        el('th', {}, 'Family'),
        el('th', {}, 'P1 strategy'),
        el('th', {}, 'P2 strategy'),
        el('th', {class: 'numeric'}, '(u₁, u₂)'),
        el('th', {class: 'numeric'}, '(π₁, π₂)'),
      ])));
      const tb = el('tbody');
      data.families.forEach((f, idx) => {
        const lb = f.lo_closed ? '[' : '(';
        const rb = f.hi_closed ? ']' : ')';
        const family = f.kind === 'vertical'
          ? `x = ${fmtValue(f.x)}, y ∈ ${lb}${fmtValue(f.y_lo)}, ${fmtValue(f.y_hi)}${rb}`
          : f.kind === 'horizontal'
            ? `y = ${fmtValue(f.y)}, x ∈ ${lb}${fmtValue(f.x_lo)}, ${fmtValue(f.x_hi)}${rb}`
            : `x ∈ ${lb}${fmtValue(f.x_lo)}, ${fmtValue(f.x_hi)}${rb}, y ∈ ${lb}${fmtValue(f.y_lo)}, ${fmtValue(f.y_hi)}${rb}`;
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(idx + 1)),
          el('td', {}, family),
          el('td', {}, fmtStrategyRange(f.p1_lo, f.p1_hi, 'r')),
          el('td', {}, fmtStrategyRange(f.p2_lo, f.p2_hi, 'c')),
          el('td', {class: 'numeric'}, fmtPairRange(f.u_lo, f.u_hi)),
          el('td', {class: 'numeric'}, fmtPairRange(f.pi_lo, f.pi_hi)),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
      card.appendChild(el('p', {class: 'muted'}, 'Open interval endpoints are limiting values; closed endpoints are included in the family.'));
    }
    appendOptiminExplanation(card);
    container.appendChild(card);
  }

  function renderOptiminNumerical(container, data) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [
      'Numerical Optimin',
      el('span', {class: 'tag'}, data.engine || 'optimin_numerical_2player.py'),
    ]));
    card.appendChild(el('p', {class: 'muted'}, `Evaluated ${data.num_candidates} candidates in ${fmtValue(data.elapsed_seconds)} seconds; candidate frontier size ${data.num_frontier}.`));
    const rows = numericalOptiminRows(data);
    const t = el('table');
    t.appendChild(el('thead', {}, el('tr', {}, [
      el('th', {}, '#'),
      el('th', {}, 'P1 strategy'),
      el('th', {}, 'P2 strategy'),
      el('th', {class: 'numeric'}, 'u₁'),
      el('th', {class: 'numeric'}, 'u₂'),
      el('th', {class: 'numeric'}, 'π₁'),
      el('th', {class: 'numeric'}, 'π₂'),
    ])));
    const tb = el('tbody');
    rows.slice(0, 30).forEach((r, idx) => {
      tb.appendChild(el('tr', {}, [
        el('td', {}, String(idx + 1)),
        el('td', {}, fmtStrategy(r.p1, 'r')),
        el('td', {}, fmtStrategy(r.p2, 'c')),
        el('td', {class: 'numeric'}, fmtValue(r.u1)),
        el('td', {class: 'numeric'}, fmtValue(r.u2)),
        el('td', {class: 'numeric'}, fmtValue(r.pi1)),
        el('td', {class: 'numeric'}, fmtValue(r.pi2)),
      ]));
    });
    t.appendChild(tb);
    card.appendChild(t);
    if (rows.length > 30) card.appendChild(el('p', {class: 'muted'}, `(showing first 30 of ${rows.length})`));
    appendOptiminExplanation(card);
    appendNumericalOptiminNote(card);
    container.appendChild(card);
  }

  function renderOptiminNumericalNplayer(container, data) {
    const card = el('div', {class: 'result'});
    const playerCount = data.players || data.action_sizes.length;
    card.appendChild(el('h3', {}, [
      'Numerical Optimin',
      el('span', {class: 'tag'}, data.engine || 'optimin_numerical_nplayer.py'),
    ]));
    card.appendChild(el('p', {class: 'muted'}, `Evaluated ${data.num_candidates} candidates in ${fmtValue(data.elapsed_seconds)} seconds; candidate frontier size ${data.num_frontier}.`));
    const rows = nplayerOptiminRows(data);
    if (!rows.length) {
      card.appendChild(el('p', {class: 'muted'}, 'No frontier points found.'));
    } else {
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        ...Array.from({length: playerCount}, (_, p) => el('th', {}, `P${p + 1} strategy`)),
        ...Array.from({length: playerCount}, (_, p) => el('th', {class: 'numeric'}, `u${p + 1}`)),
        ...Array.from({length: playerCount}, (_, p) => el('th', {class: 'numeric'}, `π${p + 1}`)),
      ])));
      const tb = el('tbody');
      rows.slice(0, 30).forEach((row, idx) => {
        const strategies = row.strategies || [];
        const u = row.u || [];
        const pi = row.pi || [];
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(idx + 1)),
          ...strategies.map(strategy => el('td', {}, fmtStrategy(strategy))),
          ...u.map(value => el('td', {class: 'numeric'}, fmtValue(value))),
          ...pi.map(value => el('td', {class: 'numeric'}, fmtValue(value))),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
      if (rows.length > 30) card.appendChild(el('p', {class: 'muted'}, `(showing first 30 of ${rows.length})`));
    }
    appendOptiminExplanation(card);
    appendNumericalOptiminNote(card);
    container.appendChild(card);
  }

  function renderNash(container, data) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [
      'Nash equilibrium',
      el('span', {class: 'tag'}, `${data.rows}×${data.cols}`),
    ]));
    if (!data.equilibria.length) {
      card.appendChild(el('p', {class: 'muted'}, 'No Nash equilibria found.'));
    } else {
      card.appendChild(el('p', {class: 'muted'}, `${data.equilibria.length} ${data.equilibria.length === 1 ? 'equilibrium' : 'equilibria'} found.`));
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        el('th', {}, 'Type'),
        el('th', {}, 'P1 strategy'),
        el('th', {}, 'P2 strategy'),
        el('th', {class: 'numeric'}, 'u₁'),
        el('th', {class: 'numeric'}, 'u₂'),
      ])));
      const tb = el('tbody');
      data.equilibria.forEach((ne, k) => {
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(k+1)),
          el('td', {}, ne.kind),
          el('td', {}, fmtStrategy(ne.x, 'r')),
          el('td', {}, fmtStrategy(ne.y, 'c')),
          el('td', {class: 'numeric'}, fmtValue(ne.u1)),
          el('td', {class: 'numeric'}, fmtValue(ne.u2)),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
    }
    container.appendChild(card);
  }

  function renderMaximin(container, data) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [
      'Maximin',
      el('span', {class: 'tag'}, data.mode === 'mixed' ? `${data.rows}×${data.cols}, mixed` : `${data.rows}×${data.cols}, pure`),
    ]));
    const t = el('table');
    t.appendChild(el('thead', {}, el('tr', {}, [
      el('th', {}, '#'),
      el('th', {}, 'P1 strategy'),
      el('th', {}, 'P2 strategy'),
      el('th', {class: 'numeric'}, 'u₁'),
      el('th', {class: 'numeric'}, 'u₂'),
      el('th', {class: 'numeric'}, 'P1 Guaranteed payoff'),
      el('th', {class: 'numeric'}, 'P2 Guaranteed payoff'),
    ])));
    const tb = el('tbody');
    data.profiles.forEach((profile, idx) => {
      tb.appendChild(el('tr', {}, [
        el('td', {}, String(idx + 1)),
        el('td', {}, fmtStrategy(profile.p1, 'r')),
        el('td', {}, fmtStrategy(profile.p2, 'c')),
        el('td', {class: 'numeric'}, fmtValue(profile.u1)),
        el('td', {class: 'numeric'}, fmtValue(profile.u2)),
        el('td', {class: 'numeric'}, fmtValue(profile.g1)),
        el('td', {class: 'numeric'}, fmtValue(profile.g2)),
      ]));
    });
    t.appendChild(tb);
    card.appendChild(t);
    card.appendChild(el('p', {class: 'muted'}, 'u₁ and u₂ are player 1’s and player 2’s expected payoffs when they play their maximin strategies.'));
    container.appendChild(card);
  }

  function renderNash2x2x2(container, data) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [
      'Nash equilibrium',
      el('span', {class: 'tag'}, '2×2×2'),
    ]));
    const rows = data.equilibria || [];
    if (!rows.length) {
      card.appendChild(el('p', {class: 'muted'}, 'No Nash equilibria found.'));
    } else {
      const noun = rows.length === 1 ? 'equilibrium entry' : 'equilibrium entries';
      card.appendChild(el('p', {class: 'muted'}, `${rows.length} ${noun} found. A component row denotes a continuum: every strategy profile between the displayed endpoints is a Nash equilibrium.`));
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        el('th', {}, 'Type'),
        el('th', {}, 'P1 strategy'),
        el('th', {}, 'P2 strategy'),
        el('th', {}, 'P3 strategy'),
        el('th', {class: 'numeric'}, 'u₁'),
        el('th', {class: 'numeric'}, 'u₂'),
        el('th', {class: 'numeric'}, 'u₃'),
      ])));
      const tb = el('tbody');
      rows.forEach((row, idx) => {
        const strategies = row.kind === 'segment'
          ? row.start_strategies.map((strategy, p) => fmtStrategyRange(strategy, row.end_strategies[p]))
          : row.strategies.map(strategy => fmtStrategy(strategy));
        const payoffs = row.kind === 'segment'
          ? row.start_payoffs.map((value, p) => fmtValueRange(value, row.end_payoffs[p]))
          : row.payoffs.map(value => fmtValue(value));
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(idx + 1)),
          el('td', {}, row.type),
          ...strategies.map(strategy => el('td', {}, strategy)),
          ...payoffs.map(value => el('td', {class: 'numeric'}, value)),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
    }
    container.appendChild(card);
  }

  function renderPureNashNplayer(container, data) {
    const card = el('div', {class: 'result'});
    const playerCount = data.players || data.action_sizes.length;
    card.appendChild(el('h3', {}, [
      'Nash equilibrium',
      el('span', {class: 'tag'}, `${data.action_sizes.join('×')}, pure`),
    ]));
    const rows = data.equilibria || [];
    if (!rows.length) {
      card.appendChild(el('p', {class: 'muted'}, 'No pure Nash equilibria found.'));
    } else {
      card.appendChild(el('p', {class: 'muted'}, `${rows.length} ${rows.length === 1 ? 'pure equilibrium' : 'pure equilibria'} found.`));
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        el('th', {}, 'Type'),
        ...Array.from({length: playerCount}, (_, p) => el('th', {}, `P${p + 1} strategy`)),
        ...Array.from({length: playerCount}, (_, p) => el('th', {class: 'numeric'}, `u${p + 1}`)),
      ])));
      const tb = el('tbody');
      rows.forEach((row, idx) => {
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(idx + 1)),
          el('td', {}, row.type || 'pure'),
          ...row.strategies.map(strategy => el('td', {}, fmtStrategy(strategy))),
          ...row.payoffs.map(value => el('td', {class: 'numeric'}, fmtValue(value))),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
    }
    container.appendChild(card);
  }

  function renderOrdinalOptiminNplayer(container, data) {
    const card = el('div', {class: 'result'});
    const playerCount = data.players || data.action_sizes.length;
    card.appendChild(el('h3', {}, [
      'Ordinal Optimin',
      el('span', {class: 'tag'}, data.engine || 'pure profiles'),
    ]));
    card.appendChild(el('p', {class: 'muted'}, 'Finds optimins restricted to the pure strategies only. These are not necessarily optimins in the mixed extension of the game.'));
    const rows = data.frontier || [];
    if (!rows.length) {
      card.appendChild(el('p', {class: 'muted'}, 'No pure Optimin profiles found.'));
    } else {
      card.appendChild(el('p', {class: 'muted'}, `${rows.length} pure frontier point${rows.length === 1 ? '' : 's'} found.`));
      const t = el('table');
      t.appendChild(el('thead', {}, el('tr', {}, [
        el('th', {}, '#'),
        ...Array.from({length: playerCount}, (_, p) => el('th', {}, `P${p + 1} strategy`)),
        ...Array.from({length: playerCount}, (_, p) => el('th', {class: 'numeric'}, `u${p + 1}`)),
        ...Array.from({length: playerCount}, (_, p) => el('th', {class: 'numeric'}, `π${p + 1}`)),
        el('th', {}, 'source'),
      ])));
      const tb = el('tbody');
      rows.forEach((row, idx) => {
        tb.appendChild(el('tr', {}, [
          el('td', {}, String(idx + 1)),
          ...row.strategies.map(strategy => el('td', {}, fmtStrategy(strategy))),
          ...row.u.map(value => el('td', {class: 'numeric'}, fmtValue(value))),
          ...row.pi.map(value => el('td', {class: 'numeric'}, fmtValue(value))),
          el('td', {}, row.source || 'pure'),
        ]));
      });
      t.appendChild(tb);
      card.appendChild(t);
    }
    appendOptiminExplanation(card);
    container.appendChild(card);
  }

  function renderPlaceholder(container, name, msg) {
    const card = el('div', {class: 'result'});
    card.appendChild(el('h3', {}, [name, el('span', {class: 'tag'}, 'note')]));
    card.appendChild(el('p', {class: 'muted'}, msg || `${name} is not available for this input.`));
    container.appendChild(card);
  }

  // ---------- solve dispatcher ----------
  async function solve(mode = state.mode) {
    setMode(mode);
    const out = $('results');
    out.innerHTML = '';
    state.lastRenderJobs = null;
    state.lastSolvedInput = null;
    $('latexExportPanel').hidden = true;
    state.exportPanelMode = null;
    clearStatus();

    const wantNash    = $('chkNash').checked;
    const wantMaximin = $('chkMaximin').checked;
    const wantOpt     = $('chkOptimin').checked;
    if (!(wantNash || wantMaximin || wantOpt)) {
      setStatus('error', 'Select at least one solver.');
      return;
    }

    let input;
    try {
      input = await collectInput();
    } catch (e) {
      setStatus('error', `Input error: ${e.message}`); return;
    }

    try {
      await ensurePyReady();
    } catch (_e) {
      return;
    }

    const solveBtn = $('solveBtn');
    const solveLabel = solveBtn?.textContent || '';
    if (solveBtn) {
      solveBtn.disabled = true;
      solveBtn.textContent = 'Solving…';
    }
    setStatus('info', 'Running solvers…');

    try {
      const jobs = [];
      if (state.players === 2) {
        const {U1, U2} = input;
        if (!U1 || !U2 || !U1.length || !U1[0].length) {
          setStatus('error', 'Input is empty.'); return;
        }
        const rows = U1.length, cols = U1[0].length;

        if (wantNash) {
          if (state.mode === 'ordinal') {
            const data = await callPy('run_pure_nash_bimatrix', U1, U2);
            jobs.push({renderer: renderPureNashNplayer, data});
          } else {
            const data = await callPy('run_nash', U1, U2, true);
            jobs.push({renderer: renderNash, data});
          }
        }

        if (wantOpt) {
          if (state.mode === 'ordinal') {
            const data = await callPy('run_optimin_pure', U1, U2);
            jobs.push({renderer: renderOptiminPure, data});
          } else {
            if (rows === 2 && cols === 2) {
              const data = await callPy('run_optimin_mixed_2x2', U1, U2);
              jobs.push({renderer: renderOptiminMixed2, data});
            } else {
              await ensureNumericalOptiminReady();
              const data = await callPy('run_optimin_numerical_2player', U1, U2);
              jobs.push({renderer: renderOptiminNumerical, data});
            }
          }
        }

        if (wantMaximin) {
          const data = await callPy('run_maximin', U1, U2, state.mode === 'cardinal');
          jobs.push({renderer: renderMaximin, data});
        }

      } else {
        // n-player
        const {sizes, payoffs} = input;
        await ensureNplayerCoreReady();
        let nashSeedProfiles = [];
        let displayedNashData = null;
        if (wantNash) {
          if (state.mode === 'ordinal') {
            displayedNashData = await callPy('run_pure_nash_nplayer', sizes, payoffs);
            nashSeedProfiles = (displayedNashData.equilibria || []).map(eq => eq.strategies);
            jobs.push({renderer: renderPureNashNplayer, data: displayedNashData});
          } else if (sizes.length === 3 && sizes.every(s => s === 2)) {
            const intPayoffs = payoffs.map(vec => vec.map(v => v));
            const data = await callPy('run_nash_2x2x2', sizes, intPayoffs);
            displayedNashData = data;
            nashSeedProfiles = data.seed_profiles || [];
            jobs.push({renderer: renderNash2x2x2, data});
          } else {
            jobs.push({
              renderer: (container, data) => renderPlaceholder(container, data.name, data.msg),
              data: {
                name: 'Nash equilibrium',
                msg: `Nash is available for 2-player games of any size and 3-player 2×2×2 games. Current input: ${sizes.length}-player game of size ${sizes.join('×')}.`,
              },
            });
          }
        }
        if (wantOpt) {
          const ordinalData = await callPy('run_ordinal_optimin_nplayer', sizes, payoffs);

          if (state.mode === 'cardinal') {
            if (!nashSeedProfiles.length && sizes.length === 3 && sizes.every(s => s === 2)) {
              const nashData = displayedNashData || await callPy('run_nash_2x2x2', sizes, payoffs);
              nashSeedProfiles = nashData.seed_profiles || [];
            }
            await ensureNumericalNplayerOptiminReady();
            const numericalData = await callPy('run_optimin_numerical_nplayer', sizes, payoffs, nashSeedProfiles);
            jobs.push({renderer: renderOptiminNumericalNplayer, data: numericalData});
          }

          jobs.push({renderer: renderOrdinalOptiminNplayer, data: ordinalData});
        }
        if (wantMaximin) {
          jobs.push({
            renderer: (container, data) => renderPlaceholder(container, data.name, data.msg),
            data: {name: 'Maximin', msg: 'Maximin is currently available for 2-player games.'},
          });
        }
      }

      renderResultJobs(jobs);
      state.lastSolvedInput = input;
      state.lastSolvedPlayers = state.players;
      setStatus('success', 'Done.');
      setTimeout(clearStatus, 1500);
    } catch (e) {
      console.error(e);
      setStatus('error', `Solver error: ${e.message || e}`);
    } finally {
      if (solveBtn) {
        solveBtn.disabled = false;
        solveBtn.textContent = solveLabel;
      }
    }
  }

  function loadLatexIntoGrid() {
    const game = parseLatexBimatrix($('latexInput').value);
    setPlayers('2');
    switchTab('grid');
    buildGrid(game.U1.length, game.U1[0].length, game.U1, game.U2);
    setStatus('success', `Loaded ${game.U1.length}×${game.U1[0].length} LaTeX game into the grid.`);
    setTimeout(clearStatus, 1500);
  }

  // ---------- wire up ----------
  document.addEventListener('DOMContentLoaded', () => {
    setMode('cardinal');
    updatePyfnVisibility();

    document.querySelectorAll('#playersToggle button').forEach(b => {
      b.addEventListener('click', () => setPlayers(b.dataset.players));
    });
    document.querySelectorAll('#solveModeToggle button[data-mode]').forEach(b => {
      b.addEventListener('click', () => setMode(b.dataset.mode));
    });
    $('nPlayers').addEventListener('change', () => {
      if (state.players !== 2) setPlayers('n');
    });

    document.querySelectorAll('.tab-btn').forEach(b => {
      b.addEventListener('click', () => switchTab(b.dataset.tab));
    });
    switchTab('grid');

    document.querySelectorAll('[data-result-format]').forEach(button => {
      button.addEventListener('click', () => setResultFormat(button.dataset.resultFormat));
    });
    setResultFormat('exact');
    $('latexExportBtn').addEventListener('click', exportLatex);
    $('bibExportBtn').addEventListener('click', exportBibtex);
    $('latexCopyBtn').addEventListener('click', copyLatexExport);

    $('gridResize').addEventListener('click', () => {
      const r = Math.max(2, Math.min(20, parseInt($('gridRows').value, 10) || 2));
      const c = Math.max(2, Math.min(20, parseInt($('gridCols').value, 10) || 2));
      const cur = readGrid();
      buildGrid(r, c, cur.U1, cur.U2);
    });
    $('gridRandom').addEventListener('click', () => {
      const r = Math.max(2, Math.min(20, parseInt($('gridRows').value, 10) || 2));
      const c = Math.max(2, Math.min(20, parseInt($('gridCols').value, 10) || 2));
      const game = randomPayoffMatrices(r, c, 0, 20);
      buildGrid(r, c, game.U1, game.U2);
      setStatus('success', `Random ${r}×${c} game generated with payoffs from 0 to 20.`);
      setTimeout(clearStatus, 1500);
    });
    buildGrid(2, 2, [[3, 0], [5, 1]], [[3, 5], [0, 1]]);

    buildPresetChips();
    buildNplayerPresetChips();

    $('pastePrefill').addEventListener('click', () => {
      $('pasteInput').value = `3,12   8,7    2,11   6,10
7,6    9,2    4,4    10,3
5,9    11,1   12,5   1,8`;
    });
    $('twoPrefill').addEventListener('click', () => {
      $('m1Input').value = `3 0\n5 1`;
      $('m2Input').value = `3 5\n0 1`;
    });
    $('latexPrefill').addEventListener('click', () => {
      $('latexInput').value = `\\begin{array}{c|cc}\n & C & D \\\\
C & 3,3 & 0,5 \\\\
D & 5,0 & 1,1\n\\end{array}`;
    });
    $('latexToGrid').addEventListener('click', () => {
      try { loadLatexIntoGrid(); }
      catch (e) { setStatus('error', `LaTeX parse error: ${e.message || e}`); }
    });
    $('pyPrefill').addEventListener('click', () => {
      $('pyRows').value = 5; $('pyCols').value = 5;
      $('pyFn1').value = `def h(i, j):\n    return min(i+2, j+2) + 2 * (1 if j > i else (-1 if j < i else 0))`;
      $('pyFn2').value = `def g(i, j):\n    return min(i+2, j+2) + 2 * (1 if i > j else (-1 if i < j else 0))`;
    });
    $('pyNPrefill').addEventListener('click', () => {
      $('nPlayers').value = 3;
      if (state.players !== 3) setPlayers('n');
      switchTab('pyfn');
      state.nSizes = [2, 2, 2];
      $('nplayerSizes').value = '2,2,2';
      $('pyfnSizes').value = '2,2,2';
      $('pyFnN').value = `def payoff(player, *actions):\n    return 1 if actions[0] == actions[1] == actions[2] else 0`;
    });

    $('nplayerRebuild').addEventListener('click', () => {
      try {
        state.nplayerInitialized = true;
        state.nSizes = parseSizesInput();
        state.nActionLabels = null;
        buildNplayerInputs();
      } catch (e) {
        setStatus('error', e.message);
      }
    });
    $('nplayerRandom').addEventListener('click', () => {
      try {
        state.nplayerInitialized = true;
        state.nSizes = parseSizesInput();
        state.nActionLabels = null;
        buildNplayerInputs();
        const total = state.nSizes.reduce((a, b) => a * b, 1);
        for (let p = 0; p < state.players; p++) {
          const values = Array.from({length: total}, () => Math.floor(Math.random() * 21));
          $(`nFlat_${p}`).value = values.join(' ');
        }
        syncFlatToTable();
        setStatus('success', `Random ${state.nSizes.join('×')} game generated with payoffs from 0 to 20.`);
        setTimeout(clearStatus, 1500);
      } catch (e) {
        setStatus('error', e.message);
      }
    });

    $('solveBtn').addEventListener('click', () => solve());
    scheduleIdlePreload();
  });
})();
