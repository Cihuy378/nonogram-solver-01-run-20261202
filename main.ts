import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Deterministic automaton for one clue over a line of n cells: gap states
// (ready to start block j), in-block states (t cells of block j placed), and
// an end state. act[i] lists the states reachable at position i that can
// still reach an accepting state, so the DP only visits live states.
function automaton(clue, n) {
  const k = clue.length;
  const gap = [], blk = [];
  let S = 0;
  for (let j = 0; j < k; j++) gap.push(S++);
  for (let j = 0; j < k; j++) { const ids = []; for (let t = 0; t < clue[j]; t++) ids.push(S++); blk.push(ids); }
  const end = S++;
  const t0 = new Int16Array(S).fill(-1), t1 = new Int16Array(S).fill(-1), acc = new Uint8Array(S);
  acc[end] = 1;
  for (let j = 0; j < k; j++) {
    t0[gap[j]] = gap[j]; t1[gap[j]] = blk[j][0];
    for (let t = 0; t < clue[j]; t++) { const s = blk[j][t]; if (t + 1 < clue[j]) t1[s] = blk[j][t + 1]; else t0[s] = j + 1 < k ? gap[j + 1] : end; }
  }
  t0[end] = end;
  const start = k > 0 ? gap[0] : end;
  if (k > 0) acc[blk[k - 1][clue[k - 1] - 1]] = 1;
  const rf = [], rb = [];
  let cur = new Uint8Array(S); cur[start] = 1; rf.push(cur);
  for (let i = 0; i < n; i++) {
    const nx = new Uint8Array(S);
    for (let s = 0; s < S; s++) if (cur[s]) { if (t0[s] >= 0) nx[t0[s]] = 1; if (t1[s] >= 0) nx[t1[s]] = 1; }
    rf.push(nx); cur = nx;
  }
  cur = Uint8Array.from(acc); rb[n] = cur;
  for (let i = n - 1; i >= 0; i--) {
    const pv = new Uint8Array(S);
    for (let s = 0; s < S; s++) if ((t0[s] >= 0 && cur[t0[s]]) || (t1[s] >= 0 && cur[t1[s]])) pv[s] = 1;
    rb[i] = pv; cur = pv;
  }
  const act = [];
  let ops = 0;
  for (let i = 0; i <= n; i++) {
    const list = [];
    for (let s = 0; s < S; s++) if (rf[i][s] && rb[i][s]) list.push(s);
    act.push(Int16Array.from(list)); ops += list.length;
  }
  return { S, t0, t1, acc, start, act, ops };
}

function solvePuzzle(W, H, rows, cols, capTotal) {
  const rowA = rows.map(c => automaton(c, W)), colA = cols.map(c => automaton(c, H));
  const maxN = Math.max(W, H);
  const maxS = Math.max(...rowA.map(a => a.S), ...colA.map(a => a.S));
  const F = new Float64Array((maxN + 1) * maxS), B = new Float64Array((maxN + 1) * maxS);
  const wf = new Float64Array(maxN), we = new Float64Array(maxN);
  const fwA = new Float64Array(maxN), ewA = new Float64Array(maxN);
  const belief = new Float64Array(W * H).fill(0.5);
  const cache = new Map();
  let work = 0, budget = capTotal, exhausted = false;

  // Weighted line DP over live states; fills fwA/ewA with the total weight
  // of completions where each cell is filled/empty. Work is charged in
  // state-steps so budgets track real cost across line sizes.
  function lineDP(A, n) {
    const S = A.S;
    work += A.ops;
    F.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
    F[A.start] = 1;
    for (let i = 0; i < n; i++) {
      const base = i * S, nb = (i + 1) * S, a = wf[i], b = we[i], act = A.act[i];
      for (let q = 0; q < act.length; q++) {
        const s = act[q], v = F[base + s]; if (v === 0) continue;
        if (b !== 0 && A.t0[s] >= 0) F[nb + A.t0[s]] += v * b;
        if (a !== 0 && A.t1[s] >= 0) F[nb + A.t1[s]] += v * a;
      }
      // Rescale each row: marginal ratios and zero patterns are unchanged,
      // but weighted counts can neither overflow nor underflow.
      let mx = 0;
      for (const s of A.act[i + 1]) if (F[nb + s] > mx) mx = F[nb + s];
      if (mx > 0) for (const s of A.act[i + 1]) F[nb + s] /= mx;
    }
    for (const s of A.act[n]) B[n * S + s] = A.acc[s];
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S, nb = (i + 1) * S, a = wf[i], b = we[i], act = A.act[i];
      let mx = 0;
      for (let q = 0; q < act.length; q++) {
        const s = act[q];
        let v = 0;
        if (b !== 0 && A.t0[s] >= 0) v += b * B[nb + A.t0[s]];
        if (a !== 0 && A.t1[s] >= 0) v += a * B[nb + A.t1[s]];
        B[base + s] = v;
        if (v > mx) mx = v;
      }
      if (mx > 0) for (let q = 0; q < act.length; q++) B[base + act[q]] /= mx;
    }
    if (B[A.start] === 0) return false;
    for (let i = 0; i < n; i++) {
      const base = i * S, nb = (i + 1) * S, act = A.act[i];
      let fw = 0, ew = 0;
      for (let q = 0; q < act.length; q++) {
        const s = act[q], v = F[base + s]; if (v === 0) continue;
        if (A.t0[s] >= 0) ew += v * B[nb + A.t0[s]];
        if (A.t1[s] >= 0) fw += v * B[nb + A.t1[s]];
      }
      fwA[i] = fw; ewA[i] = ew;
    }
    return true;
  }

  // Exact line solve on grid (0 unknown, 1 filled, 2 empty), cached by pattern.
  function exactLine(grid, isRow, idx) {
    const n = isRow ? W : H;
    work += n * 2;
    let key = isRow ? 'r' + idx + ':' : 'c' + idx + ':';
    for (let i = 0; i < n; i++) key += grid[isRow ? idx * W + i : i * W + idx];
    const hit = cache.get(key);
    if (hit) { work += n; if (hit.ok) { fwA.set(hit.fw); ewA.set(hit.ew); } return hit.ok; }
    for (let i = 0; i < n; i++) {
      const c = isRow ? grid[idx * W + i] : grid[i * W + idx];
      wf[i] = c === 2 ? 0 : 1; we[i] = c === 1 ? 0 : 1;
    }
    const ok = lineDP(isRow ? rowA[idx] : colA[idx], n);
    if (cache.size > 40000) cache.clear();
    cache.set(key, ok ? { ok, fw: Float64Array.from(fwA.slice(0, n)), ew: Float64Array.from(ewA.slice(0, n)) } : { ok });
    return ok;
  }

  let contraItem = -1;
  function propagate(grid, seedRows, seedCols) {
    const inR = new Uint8Array(H), inC = new Uint8Array(W), stack = [];
    for (const r of seedRows) if (!inR[r]) { inR[r] = 1; stack.push(r); }
    for (const c of seedCols) if (!inC[c]) { inC[c] = 1; stack.push(H + c); }
    while (stack.length) {
      const item = stack.pop(), isRow = item < H, idx = isRow ? item : item - H;
      if (isRow) inR[idx] = 0; else inC[idx] = 0;
      if (!exactLine(grid, isRow, idx)) { contraItem = item; return false; }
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
    for (let iter = 0; iter < 120; iter++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const m = cM[y * W + x]; wf[x] = m; we[x] = 1 - m; }
        if (!lineDP(rowA[y], W)) return false;
        for (let x = 0; x < W; x++) {
          const p = y * W + x; if (base[p]) continue;
          const msg = fwA[x] + ewA[x] === 0 ? 0.5 : Math.min(1 - 1e-9, Math.max(1e-9, fwA[x] / (fwA[x] + ewA[x])));
          const nv = 0.5 * rM[p] + 0.5 * msg;
          if (Math.abs(nv - rM[p]) > maxChange) maxChange = Math.abs(nv - rM[p]);
          rM[p] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const m = rM[y * W + x]; wf[y] = m; we[y] = 1 - m; }
        if (!lineDP(colA[x], H)) return false;
        for (let y = 0; y < H; y++) {
          const p = y * W + x; if (base[p]) continue;
          const msg = fwA[y] + ewA[y] === 0 ? 0.5 : Math.min(1 - 1e-9, Math.max(1e-9, fwA[y] / (fwA[y] + ewA[y])));
          const nv = 0.5 * cM[p] + 0.5 * msg;
          if (Math.abs(nv - cM[p]) > maxChange) maxChange = Math.abs(nv - cM[p]);
          cM[p] = nv;
        }
      }
      if (maxChange < 1e-5 || work > capTotal) break;
    }
    for (let p = 0; p < W * H; p++) {
      if (base[p] === 1) belief[p] = 1;
      else if (base[p] === 2) belief[p] = 0;
      else { const a = rM[p] * cM[p], b = (1 - rM[p]) * (1 - cM[p]); belief[p] = a + b === 0 ? 0.5 : a / (a + b); }
    }
    return true;
  }

  const rowP = new Float64Array(W * H).fill(0.5), colP = new Float64Array(W * H).fill(0.5);

  // Exact marginals for the given lines, combined per cell. Used to guide
  // the final exact search when belief propagation cannot be trusted.
  function refreshExact(g, rws, cls) {
    for (const y of rws) {
      if (!exactLine(g, true, y)) return false;
      for (let x = 0; x < W; x++) { const t = fwA[x] + ewA[x]; rowP[y * W + x] = t === 0 ? 0.5 : fwA[x] / t; }
    }
    for (const x of cls) {
      if (!exactLine(g, false, x)) return false;
      for (let y = 0; y < H; y++) { const t = fwA[y] + ewA[y]; colP[y * W + x] = t === 0 ? 0.5 : fwA[y] / t; }
    }
    return true;
  }
  const combP = p => {
    const a = rowP[p] * colP[p], b = (1 - rowP[p]) * (1 - colP[p]);
    return a + b === 0 ? 0.5 : a / (a + b);
  };

  // Connected components of unknown cells under shared rows/columns.
  // Lines of one component hold unknowns of that component only, so
  // components can be solved independently, smallest first.
  function components(g) {
    work += g.length >> 2;
    const rowU = Array.from({ length: H }, () => []), colU = Array.from({ length: W }, () => []);
    for (let p = 0; p < g.length; p++) if (!g[p]) { rowU[(p / W) | 0].push(p); colU[p % W].push(p); }
    const seen = new Uint8Array(g.length), comps = [];
    for (let p = 0; p < g.length; p++) {
      if (g[p] || seen[p]) continue;
      const cells = [], rws = new Set(), cls = new Set(), stack = [p];
      seen[p] = 1;
      while (stack.length) {
        const q = stack.pop(), r = (q / W) | 0, c = q % W;
        cells.push(q);
        if (!rws.has(r)) { rws.add(r); for (const t of rowU[r]) if (!seen[t]) { seen[t] = 1; stack.push(t); } }
        if (!cls.has(c)) { cls.add(c); for (const t of colU[c]) if (!seen[t]) { seen[t] = 1; stack.push(t); } }
      }
      comps.push({ cells, rws: [...rws], cls: [...cls] });
    }
    return comps;
  }

  // Probing inside one component: test unknown cells on copies and keep
  // forced or common deductions. False on contradiction.
  function probeComp(g, comp, mode) {
    const probOf = p => mode === 2 ? combP(p) : belief[p];
    for (let round = 0; round < 40; round++) {
      const unk = comp.cells.filter(p => !g[p]);
      if (!unk.length) return true;
      if (mode === 2 && !refreshExact(g, comp.rws, comp.cls)) return false;
      unk.sort((a, b) => Math.abs(probOf(b) - 0.5) - Math.abs(probOf(a) - 0.5) || a - b);
      const limit = Math.min(unk.length, 90);
      let deduced = false;
      for (let k = 0; k < limit && !deduced; k++) {
        if (work > budget) { exhausted = true; return true; }
        const q = unk[k], r = (q / W) | 0, c = q % W;
        const pref = probOf(q) >= 0.5 ? 1 : 2;
        const branches = [];
        let contra = -1;
        for (const v of [pref, pref === 1 ? 2 : 1]) {
          const gg = Int8Array.from(g); gg[q] = v; work += g.length >> 4;
          if (propagate(gg, [r], [c])) branches.push(gg);
          else { contra = v; branches.push(null); }
        }
        if (contra >= 0) {
          g[q] = contra === 1 ? 2 : 1;
          if (!propagate(g, [r], [c])) return false;
          deduced = true;
        } else {
          const [g1, g2] = branches, common = [];
          for (const p of comp.cells) if (!g[p] && g1[p] && g1[p] === g2[p]) common.push(p);
          if (common.length) {
            const sr = [], sc = [];
            for (const p of common) { g[p] = g1[p]; sr.push((p / W) | 0); sc.push(p % W); }
            if (!propagate(g, sr, sc)) return false;
            deduced = true;
          }
        }
      }
      if (!deduced) return true;
    }
    return true;
  }

  // Depth-first search over one component with an explicit stack,
  // branching on the most uncertain cell, preferred value first.
  function solveComp(g0, comp, mode) {
    const probOf = p => mode === 2 ? combP(p) : belief[p];
    const stack = [{ g: g0, tried: 0, pick: -1, vals: null }];
    while (stack.length) {
      const fr = stack[stack.length - 1];
      if (fr.tried === 0) {
        if (work > budget) { exhausted = true; return null; }
        if (!probeComp(fr.g, comp, mode)) { stack.pop(); continue; }
        if (mode === 2 && !refreshExact(fr.g, comp.rws, comp.cls)) { stack.pop(); continue; }
        let pick = -1, best = mode === 1 ? -1 : 1e9;
        for (const p of comp.cells) {
          if (fr.g[p]) continue;
          const d = Math.abs(probOf(p) - 0.5);
          if (mode === 1 ? d > best : d < best) { best = d; pick = p; }
        }
        if (pick < 0) return fr.g;
        fr.pick = pick;
        const pref = probOf(pick) >= 0.5 ? 1 : 2;
        fr.vals = [pref, pref === 1 ? 2 : 1];
        fr.tried = 1;
      }
      if (fr.tried <= 2) {
        const v = fr.vals[fr.tried - 1]; fr.tried++;
        const g2 = Int8Array.from(fr.g); g2[fr.pick] = v; work += fr.g.length >> 4;
        if (propagate(g2, [(fr.pick / W) | 0], [fr.pick % W])) stack.push({ g: g2, tried: 0, pick: -1, vals: null });
        if (work > budget) { exhausted = true; return null; }
      } else stack.pop();
    }
    return null;
  }

  function search(grid, mode) {
    let g = grid;
    while (true) {
      const comps = components(g);
      if (!comps.length) return g;
      comps.sort((a, b) => a.cells.length - b.cells.length || a.cells[0] - b.cells[0]);
      const comp = comps[0];
      const sol = solveComp(Int8Array.from(g), comp, mode);
      if (!sol) return null;
      g = sol;
      if (!propagate(g, comp.rws, comp.cls)) return null;
    }
  }

  const base = new Int8Array(W * H);
  let solved = null;
  if (propagate(base, allRows, allCols)) {
    if (countUnknown(base) === 0) solved = base;
    else {
      let seed = (W * 1000003 + H * 9176) >>> 0;
      for (const clue of rows.concat(cols)) for (const b of clue) seed = (seed * 31 + b) >>> 0;
      for (let restart = 0; restart < 2 && !solved && work < capTotal; restart++) {
        if (!runBP(base, restart === 0 ? 0 : seed)) break;
        const rounded = new Int8Array(W * H);
        for (let p = 0; p < W * H; p++) rounded[p] = base[p] ? base[p] : (belief[p] >= 0.5 ? 1 : 2);
        if (verifies(rounded)) { solved = rounded; break; }
        const badR = new Uint8Array(H), badC = new Uint8Array(W);
        for (let y = 0; y < H; y++) badR[y] = exactLine(rounded, true, y) ? 0 : 1;
        for (let x = 0; x < W; x++) badC[x] = exactLine(rounded, false, x) ? 0 : 1;
        // Attempts: fix belief-confident cells (leaving uncertain cells
        // and cells in violated lines unknown), repair contradictions by
        // unfixing suspect cells, then fall back to full search.
        const attempts = [
          { kind: 'fix', eps: 1e-4, badEps: 1e-6, mode: 0, share: 0.5 },
          { kind: 'fix', eps: 1e-6, badEps: -1, mode: 0, share: 0.6 },
          { kind: 'repair', eps: 1e-6, all: false, mode: 0, share: 0.7 },
          { kind: 'repair', eps: 1e-6, all: true, mode: 0, share: 0.8 },
          { kind: 'fix', eps: -1, badEps: -1, mode: 1, share: 0.9 },
          { kind: 'fix', eps: -1, badEps: -1, mode: 2, share: 1 },
        ];
        for (const A of attempts) {
          if (solved) break;
          exhausted = false;
          budget = Math.min(capTotal, work + (capTotal - work) * A.share + 1);
          let g = null;
          if (A.kind === 'fix') {
            g = Int8Array.from(base);
            for (let p = 0; p < W * H; p++) {
              if (g[p]) continue;
              const e = (badR[(p / W) | 0] || badC[p % W]) ? A.badEps : A.eps;
              if (e < 0 || (belief[p] > e && belief[p] < 1 - e)) continue;
              g[p] = belief[p] >= 0.5 ? 1 : 2;
            }
            if (!propagate(g, allRows, allCols)) continue;
          } else {
            // Repair: fix confident cells outside violated lines; whenever
            // propagation contradicts a line, unfix its suspect fixed cells.
            const fixed = new Uint8Array(W * H);
            for (let p = 0; p < W * H; p++) {
              if (base[p] || badR[(p / W) | 0] || badC[p % W]) continue;
              if (belief[p] >= 1 - A.eps || belief[p] <= A.eps) fixed[p] = 1;
            }
            let ok = false;
            for (let iter = 0; iter < 300 && work <= budget; iter++) {
              g = Int8Array.from(base);
              for (let p = 0; p < W * H; p++) if (fixed[p]) g[p] = belief[p] >= 0.5 ? 1 : 2;
              if (propagate(g, allRows, allCols)) { ok = true; break; }
              const isRow = contraItem < H, idx = isRow ? contraItem : contraItem - H;
              const cells = [];
              const n = isRow ? W : H;
              for (let i = 0; i < n; i++) { const p = isRow ? idx * W + i : i * W + idx; if (fixed[p]) cells.push(p); }
              if (!cells.length) {
                // The contradiction was forced through perpendicular lines:
                // suspect fixed cells in those lines instead.
                for (let i = 0; i < n; i++) {
                  const m = isRow ? H : W;
                  for (let j = 0; j < m; j++) { const p = isRow ? j * W + i : i * W + j; if (fixed[p]) cells.push(p); }
                }
              }
              if (!cells.length) break;
              if (A.all) for (const p of cells) fixed[p] = 0;
              else {
                let bp = cells[0];
                for (const p of cells) if (Math.abs(belief[p] - 0.5) < Math.abs(belief[bp] - 0.5)) bp = p;
                fixed[bp] = 0;
              }
            }
            if (!ok) continue;
          }
          const s = countUnknown(g) === 0 ? g : search(g, A.mode);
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
  return { text: lines.join('\n') + '\n', solved: !!solved, work };
}

let ids;
try {
  ids = readdirSync(IN).filter(d => existsSync(join(IN, d, 'puzzle.txt'))).sort();
} catch { ids = []; }
if (!ids.length) ids = Array.from({ length: 10 }, (_, i) => 'i' + String(i + 1).padStart(3, '0'));
// Parse all puzzles first so the work budget can be shared by size.
const puzzles = ids.map(id => {
  const ls = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = ls[0].trim().split(/\s+/).map(Number);
  const clue = l => { const t = l.trim(); return t === '0' ? [] : t.split(/\s+/).map(Number); };
  return { id, W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
});
const TOTAL_WORK = 260000000;
const weights = puzzles.map(p => Math.pow(p.W * p.H, 1.35));
const wSum = weights.reduce((a, b) => a + b, 0);
const results = puzzles.map((p, i) => solvePuzzle(p.W, p.H, p.rows, p.cols, Math.floor(TOTAL_WORK * weights[i] / wSum)));
// Second pass: hand the unused budget to puzzles still unsolved.
let remaining = TOTAL_WORK - results.reduce((a, r) => a + r.work, 0);
const unsolvedIdx = results.map((r, i) => r.solved ? -1 : i).filter(i => i >= 0);
if (remaining > 0 && unsolvedIdx.length) {
  const uSum = unsolvedIdx.reduce((a, i) => a + weights[i], 0);
  for (const i of unsolvedIdx) {
    const cap = Math.floor(remaining * weights[i] / uSum);
    if (cap <= Math.floor(TOTAL_WORK * weights[i] / wSum)) continue;
    const p = puzzles[i];
    const r = solvePuzzle(p.W, p.H, p.rows, p.cols, cap);
    if (r.solved) results[i] = r;
  }
}
puzzles.forEach((p, i) => {
  mkdirSync(join(OUT, p.id), { recursive: true });
  writeFileSync(join(OUT, p.id, 'solution.txt'), results[i].text);
});
