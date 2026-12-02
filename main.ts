import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Build the deterministic automaton for one clue: states are gap states
// (ready to start block j), in-block states (t cells of block j placed),
// and an end state. trans0/trans1 give the next state on empty/filled.
function automaton(clue) {
  const k = clue.length;
  const gap = [];
  const blk = [];
  let n = 0;
  for (let j = 0; j < k; j++) gap.push(n++);
  for (let j = 0; j < k; j++) {
    const ids = [];
    for (let t = 0; t < clue[j]; t++) ids.push(n++);
    blk.push(ids);
  }
  const end = n++;
  const t0 = new Int16Array(n).fill(-1);
  const t1 = new Int16Array(n).fill(-1);
  const acc = new Uint8Array(n);
  acc[end] = 1;
  for (let j = 0; j < k; j++) {
    t0[gap[j]] = gap[j];
    t1[gap[j]] = blk[j][0];
    for (let t = 0; t < clue[j]; t++) {
      const s = blk[j][t];
      if (t + 1 < clue[j]) t1[s] = blk[j][t + 1];
      else t0[s] = j + 1 < k ? gap[j + 1] : end;
    }
  }
  t0[end] = end;
  if (k > 0) acc[blk[k - 1][clue[k - 1] - 1]] = 1;
  return { n, t0, t1, acc, start: k > 0 ? gap[0] : end };
}

function solvePuzzle(W, H, rows, cols) {
  const rowA = rows.map(automaton);
  const colA = cols.map(automaton);
  const maxN = Math.max(W, H);
  const maxS = Math.max(...rowA.map(a => a.n), ...colA.map(a => a.n));
  const F = new Float64Array((maxN + 1) * maxS);
  const B = new Float64Array((maxN + 1) * maxS);
  const canF = new Uint8Array(maxN);
  const canE = new Uint8Array(maxN);
  const prob = new Float64Array(maxN);
  const rowP = new Float64Array(W * H).fill(0.5);
  const colP = new Float64Array(W * H).fill(0.5);
  let work = 0;
  const WORK_CAP = 400000;

  // Exact line solve: fills canF/canE/prob for the line, false on contradiction.
  function line(grid, isRow, idx) {
    const A = isRow ? rowA[idx] : colA[idx];
    const n = isRow ? W : H;
    const S = A.n;
    work++;
    F.fill(0, 0, (n + 1) * S);
    B.fill(0, 0, (n + 1) * S);
    F[A.start] = 1;
    for (let i = 0; i < n; i++) {
      const cell = isRow ? grid[idx * W + i] : grid[i * W + idx];
      const base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const v = F[base + s];
        if (v === 0) continue;
        if (cell !== 1 && A.t0[s] >= 0) F[nb + A.t0[s]] += v;
        if (cell !== 2 && A.t1[s] >= 0) F[nb + A.t1[s]] += v;
      }
    }
    for (let s = 0; s < S; s++) B[n * S + s] = A.acc[s];
    for (let i = n - 1; i >= 0; i--) {
      const cell = isRow ? grid[idx * W + i] : grid[i * W + idx];
      const base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (cell !== 1 && A.t0[s] >= 0) v += B[nb + A.t0[s]];
        if (cell !== 2 && A.t1[s] >= 0) v += B[nb + A.t1[s]];
        B[base + s] = v;
      }
    }
    const total = B[A.start];
    if (total === 0) return false;
    for (let i = 0; i < n; i++) {
      const cell = isRow ? grid[idx * W + i] : grid[i * W + idx];
      const base = i * S, nb = (i + 1) * S;
      let fw = 0, ew = 0;
      for (let s = 0; s < S; s++) {
        const v = F[base + s];
        if (v === 0) continue;
        if (cell !== 1 && A.t0[s] >= 0) ew += v * B[nb + A.t0[s]];
        if (cell !== 2 && A.t1[s] >= 0) fw += v * B[nb + A.t1[s]];
      }
      canF[i] = fw > 0 ? 1 : 0;
      canE[i] = ew > 0 ? 1 : 0;
      prob[i] = fw / total;
    }
    return true;
  }

  // Propagate forced cells until a fixed point. seed: lines to start from.
  function propagate(grid, seedRows, seedCols, trackProb) {
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    const stack = [];
    for (const r of seedRows) if (!inR[r]) { inR[r] = 1; stack.push(r); }
    for (const c of seedCols) if (!inC[c]) { inC[c] = 1; stack.push(H + c); }
    while (stack.length) {
      const item = stack.pop();
      const isRow = item < H;
      const idx = isRow ? item : item - H;
      if (isRow) inR[idx] = 0; else inC[idx] = 0;
      if (!line(grid, isRow, idx)) return false;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        const p = isRow ? idx * W + i : i * W + idx;
        if (grid[p] !== 0) continue;
        if (trackProb) { if (isRow) rowP[p] = prob[i]; else colP[p] = prob[i]; }
        let v = 0;
        if (!canF[i]) v = 2;
        else if (!canE[i]) v = 1;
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

  function search(grid) {
    if (work > WORK_CAP) return null;
    let pick = -1;
    for (let p = 0; p < grid.length; p++) if (grid[p] === 0) { pick = p; break; }
    if (pick < 0) return grid;
    const r = (pick / W) | 0, c = pick % W;
    for (const v of [1, 2]) {
      const g = Int8Array.from(grid);
      g[pick] = v;
      if (propagate(g, [r], [c], false)) {
        const s = search(g);
        if (s) return s;
      }
      if (work > WORK_CAP) return null;
    }
    return null;
  }

  const grid = new Int8Array(W * H);
  let solved = null;
  if (propagate(grid, allRows, allCols, true)) solved = search(grid);
  const out = solved || grid;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const v = out[p] !== 0 ? out[p] : ((rowP[p] + colP[p]) / 2 >= 0.5 ? 1 : 2);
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
