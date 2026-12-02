import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Deterministic automaton for one clue: gap states (ready to start block j),
// in-block states (t cells of block j placed), and an end state.
function automaton(clue) {
  const k = clue.length;
  const gap = [], blk = [];
  let n = 0;
  for (let j = 0; j < k; j++) gap.push(n++);
  for (let j = 0; j < k; j++) { const ids = []; for (let t = 0; t < clue[j]; t++) ids.push(n++); blk.push(ids); }
  const end = n++;
  const t0 = new Int16Array(n).fill(-1), t1 = new Int16Array(n).fill(-1), acc = new Uint8Array(n);
  acc[end] = 1;
  for (let j = 0; j < k; j++) {
    t0[gap[j]] = gap[j]; t1[gap[j]] = blk[j][0];
    for (let t = 0; t < clue[j]; t++) { const s = blk[j][t]; if (t + 1 < clue[j]) t1[s] = blk[j][t + 1]; else t0[s] = j + 1 < k ? gap[j + 1] : end; }
  }
  t0[end] = end;
  if (k > 0) acc[blk[k - 1][clue[k - 1] - 1]] = 1;
  return { n, t0, t1, acc, start: k > 0 ? gap[0] : end };
}

function solvePuzzle(W, H, rows, cols) {
  const rowA = rows.map(automaton), colA = cols.map(automaton);
  const maxN = Math.max(W, H);
  const maxS = Math.max(...rowA.map(a => a.n), ...colA.map(a => a.n));
  const F = new Float64Array((maxN + 1) * maxS), B = new Float64Array((maxN + 1) * maxS);
  const wf = new Float64Array(maxN), we = new Float64Array(maxN);
  const fwA = new Float64Array(maxN), ewA = new Float64Array(maxN);
  const belief = new Float64Array(W * H).fill(0.5);
  let work = 0;

  // Weighted line DP: wf/we are per-cell weights for filled/empty.
  // Fills fwA/ewA with total weight of completions where each cell is filled/empty.
  function lineDP(A, n) {
    const S = A.n;
    work++;
    F.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
    F[A.start] = 1;
    for (let i = 0; i < n; i++) {
      const base = i * S, nb = (i + 1) * S, a = wf[i], b = we[i];
      for (let s = 0; s < S; s++) {
        const v = F[base + s]; if (v === 0) continue;
        if (b !== 0 && A.t0[s] >= 0) F[nb + A.t0[s]] += v * b;
        if (a !== 0 && A.t1[s] >= 0) F[nb + A.t1[s]] += v * a;
      }
    }
    for (let s = 0; s < S; s++) B[n * S + s] = A.acc[s];
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S, nb = (i + 1) * S, a = wf[i], b = we[i];
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (b !== 0 && A.t0[s] >= 0) v += b * B[nb + A.t0[s]];
        if (a !== 0 && A.t1[s] >= 0) v += a * B[nb + A.t1[s]];
        B[base + s] = v;
      }
    }
    if (B[A.start] === 0) return false;
    for (let i = 0; i < n; i++) {
      const base = i * S, nb = (i + 1) * S;
      let fw = 0, ew = 0;
      for (let s = 0; s < S; s++) {
        const v = F[base + s]; if (v === 0) continue;
        if (A.t0[s] >= 0) ew += v * B[nb + A.t0[s]];
        if (A.t1[s] >= 0) fw += v * B[nb + A.t1[s]];
      }
      fwA[i] = fw; ewA[i] = ew;
    }
    return true;
  }

  // Exact line solve on grid (0 unknown, 1 filled, 2 empty); false on contradiction.
  function exactLine(grid, isRow, idx) {
    const n = isRow ? W : H;
    for (let i = 0; i < n; i++) {
      const c = isRow ? grid[idx * W + i] : grid[i * W + idx];
      wf[i] = c === 2 ? 0 : 1; we[i] = c === 1 ? 0 : 1;
    }
    return lineDP(isRow ? rowA[idx] : colA[idx], n);
  }

  function propagate(grid, seedRows, seedCols) {
    const inR = new Uint8Array(H), inC = new Uint8Array(W), stack = [];
    for (const r of seedRows) if (!inR[r]) { inR[r] = 1; stack.push(r); }
    for (const c of seedCols) if (!inC[c]) { inC[c] = 1; stack.push(H + c); }
    while (stack.length) {
      const item = stack.pop(), isRow = item < H, idx = isRow ? item : item - H;
      if (isRow) inR[idx] = 0; else inC[idx] = 0;
      if (!exactLine(grid, isRow, idx)) return false;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        const p = isRow ? idx * W + i : i * W + idx;
        if (grid[p] !== 0) continue;
        let v = 0;
        if (fwA[i] === 0) v = 2; else if (ewA[i] === 0) v = 1;
        if (v) {
          grid[p] = v;
          if (isRow) { if (!inC[i]) { inC[i] = 1; stack.push(H + i); } }
          else if (!inR[i]) { inR[i] = 1; stack.push(i); }
        }
      }
    }
    return true;
  }

  const allRows = Array.from({ length: H }, (_, i) => i);
  const allCols = Array.from({ length: W }, (_, i) => i);
  const countUnknown = g => { let u = 0; for (const v of g) if (!v) u++; return u; };

  function verifies(g) {
    for (let y = 0; y < H; y++) if (!exactLine(g, true, y)) return false;
    for (let x = 0; x < W; x++) if (!exactLine(g, false, x)) return false;
    return true;
  }

  // Belief propagation between row and column factors; fills belief[].
  function runBP(base, seed) {
    const rM = new Float64Array(W * H), cM = new Float64Array(W * H);
    let s = seed >>> 0;
    const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    for (let p = 0; p < W * H; p++) {
      const init = seed === 0 ? 0.5 : 0.4 + 0.2 * rnd();
      rM[p] = base[p] === 1 ? 1 : base[p] === 2 ? 0 : init;
      cM[p] = rM[p];
    }
    const bel = p => { const a = rM[p] * cM[p], b = (1 - rM[p]) * (1 - cM[p]); return a + b === 0 ? 0.5 : a / (a + b); };
    for (let iter = 0; iter < 220; iter++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const m = cM[y * W + x]; wf[x] = m; we[x] = 1 - m; }
        if (!lineDP(rowA[y], W)) return false;
        for (let x = 0; x < W; x++) {
          const p = y * W + x; if (base[p]) continue;
          const msg = fwA[x] + ewA[x] === 0 ? 0.5 : fwA[x] / (fwA[x] + ewA[x]);
          const nv = 0.5 * rM[p] + 0.5 * msg;
          maxChange = Math.max(maxChange, Math.abs(nv - rM[p])); rM[p] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const m = rM[y * W + x]; wf[y] = m; we[y] = 1 - m; }
        if (!lineDP(colA[x], H)) return false;
        for (let y = 0; y < H; y++) {
          const p = y * W + x; if (base[p]) continue;
          const msg = fwA[y] + ewA[y] === 0 ? 0.5 : fwA[y] / (fwA[y] + ewA[y]);
          const nv = 0.5 * cM[p] + 0.5 * msg;
          maxChange = Math.max(maxChange, Math.abs(nv - cM[p])); cM[p] = nv;
        }
      }
      if (maxChange < 1e-6) break;
    }
    for (let p = 0; p < W * H; p++) belief[p] = base[p] === 1 ? 1 : base[p] === 2 ? 0 : bel(p);
    return true;
  }

  let budget = 0, exhausted = false;

  // Probing: test unknown cells on copies; keep forced/common deductions.
  function probe(grid) {
    for (let round = 0; round < 40; round++) {
      const unk = [];
      for (let p = 0; p < grid.length; p++) if (!grid[p]) unk.push(p);
      if (!unk.length) return true;
      unk.sort((a, b) => Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5) || a - b);
      const limit = Math.min(unk.length, 90);
      let deduced = false;
      for (let k = 0; k < limit && !deduced; k++) {
        if (work > budget) { exhausted = true; return true; }
        const q = unk[k], r = (q / W) | 0, c = q % W;
        const pref = belief[q] >= 0.5 ? 1 : 2;
        const branches = [];
        let contra = -1;
        for (const v of [pref, pref === 1 ? 2 : 1]) {
          const g = Int8Array.from(grid); g[q] = v;
          if (propagate(g, [r], [c])) branches.push(g);
          else { contra = v; branches.push(null); }
        }
        if (contra >= 0) {
          grid[q] = contra === 1 ? 2 : 1;
          if (!propagate(grid, [r], [c])) return false;
          deduced = true;
        } else {
          const [g1, g2] = branches;
          const common = [];
          for (let p = 0; p < grid.length; p++) if (!grid[p] && g1[p] && g1[p] === g2[p]) common.push(p);
          if (common.length) {
            const sr = [], sc = [];
            for (const p of common) { grid[p] = g1[p]; sr.push((p / W) | 0); sc.push(p % W); }
            if (!propagate(grid, sr, sc)) return false;
            deduced = true;
          }
        }
      }
      if (!deduced) return true;
    }
    return true;
  }

  function search(grid) {
    if (work > budget) { exhausted = true; return null; }
    if (!probe(grid)) return null;
    let pick = -1, best = 1e9;
    for (let p = 0; p < grid.length; p++) {
      if (grid[p]) continue;
      const d = Math.abs(belief[p] - 0.5);
      if (d < best) { best = d; pick = p; }
    }
    if (pick < 0) return grid;
    const r = (pick / W) | 0, c = pick % W;
    const pref = belief[pick] >= 0.5 ? 1 : 2;
    for (const v of [pref, pref === 1 ? 2 : 1]) {
      const g = Int8Array.from(grid); g[pick] = v;
      if (propagate(g, [r], [c])) { const s = search(g); if (s) return s; }
      if (work > budget) { exhausted = true; return null; }
    }
    return null;
  }

  const base = new Int8Array(W * H);
  let solved = null;
  if (propagate(base, allRows, allCols)) {
    if (countUnknown(base) === 0) solved = base;
    else {
      // Deterministic seed from the clues for BP restarts.
      let seed = (W * 1000003 + H * 9176) >>> 0;
      for (const clue of rows.concat(cols)) for (const b of clue) seed = (seed * 31 + b) >>> 0;
      const area = W * H;
      const attempts = [];
      runBP(base, 0);
      attempts.push({ t: 0.99, cap: area * 30 });
      attempts.push({ t: 0.9999, cap: area * 30 });
      attempts.push({ t: 0, cap: area * 40 });
      for (const att of attempts) {
        if (solved) break;
        exhausted = false;
        budget = work + att.cap;
        const g = Int8Array.from(base);
        if (att.t > 0) for (let p = 0; p < g.length; p++) if (!g[p]) {
          if (belief[p] >= att.t) g[p] = 1; else if (belief[p] <= 1 - att.t) g[p] = 2;
        }
        if (!propagate(g, allRows, allCols)) continue;
        if (countUnknown(g) === 0) { solved = g; break; }
        const s = search(g);
        if (s && verifies(s)) { solved = s; break; }
      }
      if (!solved) {
        // One BP restart from a perturbed start, then retry the strictest fix.
        runBP(base, seed);
        exhausted = false;
        budget = work + area * 30;
        const g = Int8Array.from(base);
        for (let p = 0; p < g.length; p++) if (!g[p]) {
          if (belief[p] >= 0.9999) g[p] = 1; else if (belief[p] <= 0.0001) g[p] = 2;
        }
        if (propagate(g, allRows, allCols)) {
          const s = countUnknown(g) === 0 ? g : search(g);
          if (s && verifies(s)) solved = s;
        }
      }
    }
  }
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const v = solved ? solved[p] : (base[p] !== 0 ? base[p] : (belief[p] >= 0.5 ? 1 : 2));
      s += v === 1 ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

let ids;
try {
  ids = readdirSync(IN).filter(d => existsSync(join(IN, d, 'puzzle.txt'))).sort();
} catch { ids = []; }
if (!ids.length) ids = Array.from({ length: 10 }, (_, i) => 'i' + String(i + 1).padStart(3, '0'));
for (const id of ids) {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].trim().split(/\s+/).map(Number);
  const clue = l => { const t = l.trim(); return t === '0' ? [] : t.split(/\s+/).map(Number); };
  const rows = ls.slice(1, 1 + H).map(clue);
  const cols = ls.slice(1 + H, 1 + H + W).map(clue);
  const ans = solvePuzzle(W, H, rows, cols);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), ans);
}
