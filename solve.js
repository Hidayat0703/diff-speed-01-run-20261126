// Fast line diff: run(input) returns exactly what makefun-diff 1.0.0 returns for
// { old, new }, but much faster. The output rule (from the competition spec):
// lines are cut after every '\n' (a trailing line without '\n' is a line too); the
// common prefix is kept, then the common suffix of what is left; between them
// Myers's greedy search runs, keeping on each diagonal the path reaching furthest
// into the old text, deletion preferred when deletion and insertion reach the same
// point, never stepping past either text's end, no edge pruning, following every
// run of equal lines as far as it goes; the first path to reach both ends wins.
// The patch is then formatted with 3 lines of context and hunks merged when at
// most 6 kept lines apart.
//
// Speed comes from three changes vs the reference: lines are interned to integer
// ids (one Map pass, then the hot loop compares ints in typed arrays), the search
// keeps furthest-x per diagonal in flat Int32Array layers (no objects, no linked
// lists), and the edit script is recovered by walking those layers backwards —
// the step taken at each layer is recomputed from the layer below, which is
// exactly the forward rule, so the recovered script is the forward script.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;

// Run kinds, internal only.
const KEEP = 0;
const DEL = 1;
const INS = 2;

/** The number of lines in a text split on '\n': every part but a trailing empty one. */
function lineCount(parts) {
  return parts.length - (parts[parts.length - 1] === '' ? 1 : 0);
}

/**
 * The edit script of a into b as forward-ordered runs: { kinds, counts } with
 * kinds drawn from KEEP/DEL/INS. a and b hold integer line ids.
 *
 * Layers: layer d holds the furthest x (old lines consumed) reached on each
 * diagonal k after d edits and its snake, or -1 when the diagonal was
 * unreachable. Only diagonals with k = -d, -d+2, ..., d exist, so layer d is
 * stored densely: entry j = (k + d) / 2, at base(d) + j, where
 * base(d) = d * (d + 5) / 2 + 1. Each layer carries a -1 sentinel on both sides,
 * written when the layer finishes, so the edge diagonals read their missing
 * neighbour as unreachable with no special case. The layers are the whole
 * search history, so backtracking can recompute every step exactly.
 *
 * Each layer is built in one fused pass: the edit step of a diagonal (a
 * branchless max of the two candidates, an invalid candidate counting as -1,
 * the deletion winning ties), then its snake at once. Only diagonal K = n - m
 * can reach both ends, so termination is checked on that diagonal alone.
 */
function myersRuns(a, b) {
  const n = a.length;
  const m = b.length;
  if (n === 0 && m === 0) return { kinds: [], counts: [] };
  const K = n - m;

  let cap = 4096; // layers held
  let hist = new Int32Array((((cap * (cap + 5)) >> 1) + 1) + cap + 2);
  // d = 0: the opening snake from (0, 0); its sentinels are -1.
  let x = 0;
  while (x < n && x < m && a[x] === b[x]) x++;
  hist[1] = x;
  hist[0] = -1;
  hist[2] = -1;
  let D = 0;
  if (x < n || x < m) {
    outer: for (let d = 1; d <= n + m; d++) {
      // Grow the store if layer d does not fit (rare: cap starts at 4096).
      if ((((d * (d + 5)) >> 1) + 1) + d + 2 > hist.length) {
        let next = cap;
        while ((((d * (d + 5)) >> 1) + 1) + d + 2 > (((next * (next + 5)) >> 1) + 1) + next + 2) next *= 2;
        const bigger = new Int32Array((((next * (next + 5)) >> 1) + 1) + next + 2);
        bigger.set(hist);
        hist = bigger;
        cap = next;
      }
      const off = ((d * (d + 5)) >> 1) + 1;
      const poff = (((d - 1) * (d + 4)) >> 1) + 1;
      // j runs 0..d (k = -d..d); the deletion candidate sits at poff + j - 1
      // and the insertion candidate at poff + j, each advancing by one. An
      // invalid candidate counts as -1, so the larger of the two post-edit x
      // values is the step taken, the deletion winning ties — exactly the
      // forward rule, with no branches. The snake follows at once.
      let i1 = poff - 1;
      let i2 = poff;
      let w = off;
      for (let j = 0, k = -d; j <= d; j++, k += 2) {
        const x1 = hist[i1++];
        const x2 = hist[i2++];
        const delX = x1 >= 0 && x1 < n ? x1 + 1 : -1;
        const insX = x2 >= 0 && x2 - (k + 1) < m ? x2 : -1;
        const px = delX >= insX ? delX : insX;
        if (px < 0) {
          hist[w++] = -1;
          continue;
        }
        let y = px - k;
        let sx = px;
        while (sx < n && y < m && a[sx] === b[y]) {
          sx++;
          y++;
        }
        hist[w++] = sx;
        if (k === K && sx >= n) {
          D = d;
          break outer;
        }
      }
      // Sentinels of this layer, for the next layer's edge diagonals.
      hist[off - 1] = -1;
      hist[off + d + 1] = -1;
    }
  }

  // Walk the layers backwards. At each layer the step taken is recomputed from
  // the layer below with the forward rule, so the script is the forward one.
  // Runs are collected in reverse, merging neighbours of one kind.
  const rk = [];
  const rc = [];
  const pushRev = (kind, count) => {
    if (count <= 0) return;
    if (rk.length !== 0 && rk[rk.length - 1] === kind) rc[rc.length - 1] += count;
    else {
      rk.push(kind);
      rc.push(count);
    }
  };
  let d = D;
  let k = K;
  x = n;
  while (d > 0) {
    const poff = (((d - 1) * (d + 4)) >> 1) + 1;
    const j = (k + d) >> 1;
    const x1 = hist[poff + j - 1];
    const x2 = hist[poff + j];
    const delOk = x1 >= 0 && x1 < n;
    const insOk = x2 >= 0 && x2 - (k + 1) < m;
    let xe;
    let del;
    if (delOk && (!insOk || x1 + 1 >= x2)) {
      xe = x1 + 1;
      del = true;
    } else {
      xe = x2;
      del = false;
    }
    pushRev(KEEP, x - xe); // the snake that ended this layer
    if (del) {
      pushRev(DEL, 1);
      x = xe - 1;
      k = k - 1;
    } else {
      pushRev(INS, 1);
      x = xe;
      k = k + 1;
    }
    d--;
  }
  pushRev(KEEP, x); // the opening snake

  rk.reverse();
  rc.reverse();
  return { kinds: rk, counts: rc };
}

/** A patch line: its op, the line's text, a newline, and '%' on a line of its own when the line had none. */
function written(op, part, hasNL) {
  return hasNL ? op + part + '\n' : op + part + '\n%\n';
}

/** make.fun's patch of the two texts, from their split parts and the edit runs. */
function buildPatch(aParts, bParts, kinds, counts) {
  const n = lineCount(aParts);
  const m = lineCount(bParts);
  // Change groups: each a stretch of deletions and insertions between kept lines.
  const groups = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < kinds.length; i++) {
    const kind = kinds[i];
    const count = counts[i];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let g = groups[groups.length - 1];
    if (g === undefined || g.o + g.dels !== o || g.p + g.ins !== p) {
      g = { o, p, dels: 0, ins: 0 };
      groups.push(g);
    }
    if (kind === DEL) {
      g.dels += count;
      o += count;
      deleted += count;
    } else {
      g.ins += count;
      p += count;
      inserted += count;
    }
  }
  // Hunks: change groups at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const g of groups) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && g.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(g);
    else hunks.push([g]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const g of h) {
      for (; at < g.o; at++) out.push(written('=', aParts[at], at < aParts.length - 1));
      for (let i = 0; i < g.dels; i++) out.push(written('-', aParts[g.o + i], g.o + i < aParts.length - 1));
      for (let i = 0; i < g.ins; i++) out.push(written('+', bParts[g.p + i], g.p + i < bParts.length - 1));
      at = g.o + g.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aParts[at], at < aParts.length - 1));
  }
  return out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const aParts = input.old.split('\n');
  const bParts = input.new.split('\n');
  const n = lineCount(aParts);
  const m = lineCount(bParts);

  // Intern lines to ids, one Map shared by both texts. A line is its text
  // before the '\n' plus whether it had one (only a last line can lack it),
  // so the id is the part's id doubled plus that bit: equality of ids is
  // equality of lines, newline included. No line string is ever built: the
  // split parts are interned as they are, and the patch writes them back.
  const ids = new Map();
  const a = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let pid = ids.get(aParts[i]);
    if (pid === undefined) {
      pid = ids.size;
      ids.set(aParts[i], pid);
    }
    a[i] = pid * 2 + (i < aParts.length - 1 ? 1 : 0);
  }
  const b = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    let pid = ids.get(bParts[i]);
    if (pid === undefined) {
      pid = ids.size;
      ids.set(bParts[i], pid);
    }
    b[i] = pid * 2 + (i < bParts.length - 1 ? 1 : 0);
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const mid = myersRuns(
    a.subarray(prefix, n - suffix),
    b.subarray(prefix, m - suffix),
  );
  const kinds = [];
  const counts = [];
  if (prefix > 0) {
    kinds.push(KEEP);
    counts.push(prefix);
  }
  for (let i = 0; i < mid.kinds.length; i++) {
    kinds.push(mid.kinds[i]);
    counts.push(mid.counts[i]);
  }
  if (suffix > 0) {
    kinds.push(KEEP);
    counts.push(suffix);
  }
  return buildPatch(aParts, bParts, kinds, counts);
}
