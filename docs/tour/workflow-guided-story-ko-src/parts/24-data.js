  // ---------- the running example (illustrative values, computed once at load) ----------
  // Twelve SEM images in three stripes of four, over a square grid of contact holes. Every number the tour
  // shows comes from here: an error model made up for the tour, run through the same steps the code takes
  // (stitching by least squares, drift curves per stripe, RANSAC with τ = 0.5 nm, the residual). Nothing
  // here was measured.
  // Units: 1 scene unit = 1.28 µm on the mask, so that an image (2.88 µm) is 2.25 units wide; errors in nm.
  // Design frame (X, Y) is y-up; the 3D view lays it flat with x = X and z = −Y.
  const rng = (seed) => {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  };
  const RND = rng(20261130);
  const gauss = () => Math.sqrt(-2 * Math.log(Math.max(1e-9, RND()))) * Math.cos(2 * Math.PI * RND());
  const UM = 1.28;
  const TS = 2.25;
  const STEP = 1.8;
  const PITCH = 0.3;
  const CR = 0.07;
  const r3 = (x) => Math.round(x * 1000) / 1000;

  // Images in measurement order: up the first stripe, down the second, up the third (serpentine).
  const TILES = [];
  for (let s = 0; s < 3; s++) {
    for (let k = 0; k < 4; k++) {
      const r = s % 2 ? 3 - k : k;
      TILES.push({ i: TILES.length, s: s, r: r, X: (s - 1) * STEP, Y: (r - 1.5) * STEP });
    }
  }
  const inTile = (t, X, Y, m) => Math.abs(X - t.X) <= TS / 2 - m && Math.abs(Y - t.Y) <= TS / 2 - m;
  // stage errors of the images (nm): where each image really was, against its recorded position
  const STAGE = TILES.map(() => [3.2 * gauss(), 3.2 * gauss()]);
  STAGE[5] = [4.1, -2.2];
  STAGE[10] = [-3.0, 3.4];

  // The contact holes: a square grid, kept where some image holds the whole hole.
  const CON = [];
  for (let j = -13; j <= 13; j++) {
    for (let i = -10; i <= 10; i++) {
      const X = r3(0.1 + PITCH * i);
      const Y = r3(0.1 + PITCH * j);
      if (TILES.some((t) => inTile(t, X, Y, CR))) CON.push({ k: CON.length, X: X, Y: Y });
    }
  }
  const nearest = (X, Y) => CON.reduce((b, c) => (Math.hypot(c.X - X, c.Y - Y) < Math.hypot(b.X - X, b.Y - Y) ? c : b), CON[0]).k;
  const IA = nearest(1.0, 1.0);    // contact A: in images 6 and 11
  const IB = nearest(-0.5, -1.1);  // contact B: a defect
  // Holes cut by an image's edge (dropped by the detection there), per image, as [X, Y]: the grid goes on
  // beyond the measured area, so the outer images cut holes too.
  const CUT = TILES.map((t) => {
    const out = [];
    for (let j = -16; j <= 16; j++) {
      for (let i = -13; i <= 13; i++) {
        const X = r3(0.1 + PITCH * i);
        const Y = r3(0.1 + PITCH * j);
        if (!inTile(t, X, Y, CR) && inTile(t, X, Y, -CR)) out.push([X, Y]);
      }
    }
    return out;
  });

  // The error model (nm): a smooth mask error with B's defect, the SEM's affine error, a drift per stripe
  // along y, and the noise of each measured centre.
  const AFF = (X, Y) => [1.1 + 0.05 * X - 0.36 * Y, -0.7 + 0.33 * X + 0.3 * Y];
  const DRIFT = [[0.8, 0.55, 0.3], [-0.9, 0.7, 1.2], [0.7, 0.5, -0.6]];
  const driftAt = (s, Y) => {
    const d = DRIFT[s];
    return [d[0] * Math.sin(d[1] * Y + d[2]), 0.5 * d[0] * Math.cos(d[1] * Y + d[2])];
  };
  CON.forEach((c) => {
    c.m = [0.25 * Math.sin(0.9 * c.X + 0.4) * Math.cos(0.5 * c.Y) + 0.08 * gauss(), 0.22 * Math.cos(0.7 * c.X) * Math.sin(0.6 * c.Y + 0.3) + 0.08 * gauss()];
  });
  CON[IB].m = [3.4, -2.6];

  // Observations: each image measures every whole hole inside it. e: SEM − design of the hole as the
  // image saw it, in the image's true place (nm); the image is then laid at its recorded place, which
  // adds minus its stage error.
  const OBS = [];
  TILES.forEach((t) => {
    t.obs = [];
    CON.forEach((c) => {
      if (!inTile(t, c.X, c.Y, CR)) return;
      const a = AFF(c.X, c.Y);
      const d = driftAt(t.s, c.Y);
      const o = { t: t.i, c: c.k, e: [c.m[0] + a[0] + d[0] + 0.12 * gauss(), c.m[1] + a[1] + d[1] + 0.12 * gauss()] };
      o.k = OBS.length;
      OBS.push(o);
      t.obs.push(o.k);
    });
  });
  // Ties: the same hole in two overlapping images.
  const TIES = [];
  CON.forEach((c) => {
    const os = OBS.filter((o) => o.c === c.k);
    for (let a = 0; a < os.length; a++) for (let b = a + 1; b < os.length; b++) TIES.push([os[a].k, os[b].k]);
  });
  // Stitching: one shift per image (nm), all ties at once by least squares, mean shift zero (the gauge).
  const nomOf = (o) => [o.e[0] - STAGE[o.t][0], o.e[1] - STAGE[o.t][1]];
  const SHIFT = TILES.map(() => [0, 0]);
  for (let it = 0; it < 400; it++) {
    TILES.forEach((t) => {
      let sx = 0;
      let sy = 0;
      let n = 0;
      TIES.forEach((tie) => {
        const p = OBS[tie[0]];
        const q = OBS[tie[1]];
        if (p.t !== t.i && q.t !== t.i) return;
        const me = p.t === t.i ? p : q;
        const ot = p.t === t.i ? q : p;
        const a = nomOf(me);
        const b = nomOf(ot);
        sx += b[0] + SHIFT[ot.t][0] - a[0];
        sy += b[1] + SHIFT[ot.t][1] - a[1];
        n++;
      });
      if (n) SHIFT[t.i] = [sx / n, sy / n];
    });
    const mx = SHIFT.reduce((s, v) => s + v[0], 0) / SHIFT.length;
    const my = SHIFT.reduce((s, v) => s + v[1], 0) / SHIFT.length;
    SHIFT.forEach((v) => { v[0] -= mx; v[1] -= my; });
  }
  // SEM − design of each observation after stitching (nm)
  const stOf = (o) => { const a = nomOf(o); return [a[0] + SHIFT[o.t][0], a[1] + SHIFT[o.t][1]]; };
  const obsA = OBS.filter((o) => o.c === IA);
  const GAP_A = [nomOf(obsA[0])[0] - nomOf(obsA[1])[0], nomOf(obsA[0])[1] - nomOf(obsA[1])[1]];
  const GAP_A3 = [stOf(obsA[0])[0] - stOf(obsA[1])[0], stOf(obsA[0])[1] - stOf(obsA[1])[1]];

  // Matching and merging: one SEM − design per hole, the mean of its observations.
  const mergeBy = (fn) => CON.map((c) => {
    const os = OBS.filter((o) => o.c === c.k).map(fn);
    return [os.reduce((s, v) => s + v[0], 0) / os.length, os.reduce((s, v) => s + v[1], 0) / os.length];
  });
  const ERR = mergeBy(stOf);

  // Drift per stripe: the mean SEM − design per row of each stripe's own holes, smoothed by a local
  // straight-line fit; one straight line through the rows of all stripes stays for the affine.
  const ROWS = [];
  for (let j = -13; j <= 13; j++) {
    const Y = r3(0.1 + PITCH * j);
    if (CON.some((c) => c.Y === Y)) ROWS.push(Y);
  }
  const lineFit = (pts, w) => {
    let sw = 0; let sx = 0; let sy = 0; let sxx = 0; let sxy = 0;
    pts.forEach((p, i) => {
      const k = w ? w[i] : 1;
      sw += k; sx += k * p[0]; sy += k * p[1]; sxx += k * p[0] * p[0]; sxy += k * p[0] * p[1];
    });
    const d = sw * sxx - sx * sx;
    const b = Math.abs(d) < 1e-12 ? 0 : (sw * sxy - sx * sy) / d;
    return [(sy - b * sx) / sw, b];
  };
  const WIN = 2.4;
  const FENCE = [0, 1, 2].map((s) => {
    const rows = ROWS.map((Y) => {
      const os = OBS.filter((o) => TILES[o.t].s === s && CON[o.c].Y === Y && o.c !== IB);
      return os.length ? [Y, os.reduce((a, o) => a + stOf(o)[0], 0) / os.length, os.reduce((a, o) => a + stOf(o)[1], 0) / os.length] : null;
    }).filter(Boolean);
    const curve = rows.map((r) => {
      const near = rows.filter((q) => Math.abs(q[0] - r[0]) <= WIN / 2);
      const w = near.map((q) => 1 - Math.pow(Math.abs(q[0] - r[0]) / (WIN / 2 + 1e-9), 3));
      const fx = lineFit(near.map((q) => [q[0], q[1]]), w);
      const fy = lineFit(near.map((q) => [q[0], q[2]]), w);
      return [r[0], fx[0] + fx[1] * r[0], fy[0] + fy[1] * r[0]];
    });
    return { s: s, rows: rows, curve: curve };
  });
  const allRows = [].concat(...FENCE.map((f) => f.rows));
  const LINE_X = lineFit(allRows.map((r) => [r[0], r[1]]));
  const LINE_Y = lineFit(allRows.map((r) => [r[0], r[2]]));
  const bendAt = (s, Y) => {
    const cv = FENCE[s].curve;
    let k = 0;
    cv.forEach((q, i) => { if (Math.abs(q[0] - Y) < Math.abs(cv[k][0] - Y)) k = i; });
    return [cv[k][1] - (LINE_X[0] + LINE_X[1] * Y), cv[k][2] - (LINE_Y[0] + LINE_Y[1] * Y)];
  };
  const ERR2 = mergeBy((o) => {
    const v = stOf(o);
    const b = bendAt(TILES[o.t].s, CON[o.c].Y);
    return [v[0] - b[0], v[1] - b[1]];
  });

  // RANSAC on the drift-corrected holes: three holes, the exact affine through them, the holes within
  // τ = 0.5 nm counted; the most counted wins, then least squares on its inliers gives G.
  const TAU = 0.5;
  const solve3 = (M, v) => {
    const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(M);
    return [0, 1, 2].map((c) => det(M.map((row, i) => row.map((x, j) => (j === c ? v[i] : x)))) / D);
  };
  const CX = CON.reduce((s, c) => s + c.X, 0) / CON.length;
  const CY = CON.reduce((s, c) => s + c.Y, 0) / CON.length;
  // an affine as [tx, ax, bx, ty, ay, by]: SEM − design = t + (a, b)·(X − CX, Y − CY)
  const affAt = (g, X, Y) => [g[0] + g[1] * (X - CX) + g[2] * (Y - CY), g[3] + g[4] * (X - CX) + g[5] * (Y - CY)];
  const resOf = (g, k, err) => { const p = affAt(g, CON[k].X, CON[k].Y); return [err[k][0] - p[0], err[k][1] - p[1]]; };
  const inliersOf = (g, err) => CON.map((c) => { const r = resOf(g, c.k, err); return Math.hypot(r[0], r[1]) < TAU; });
  const fitLS = (ks, err) => {
    const N = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const bx = [0, 0, 0];
    const by = [0, 0, 0];
    ks.forEach((k) => {
      const u = [1, CON[k].X - CX, CON[k].Y - CY];
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) N[i][j] += u[i] * u[j];
        bx[i] += u[i] * err[k][0];
        by[i] += u[i] * err[k][1];
      }
    });
    const a = solve3(N, bx);
    const b = solve3(N, by);
    return [a[0], a[1], a[2], b[0], b[1], b[2]];
  };
  const MSQ = CON.reduce((s, c) => s + (c.X - CX) * (c.X - CX) + (c.Y - CY) * (c.Y - CY), 0) / CON.length;
  const ITERS = [];
  {
    let best = null;
    let need = 10000;
    // the second sample holds B, so that the tour shows a model a defect pulls away
    for (let it = 0; it < 60 && it < need; it++) {
      let tri;
      for (;;) {
        tri = [0, 1, 2].map(() => Math.floor(RND() * CON.length));
        if (it === 1) tri[0] = IB;
        if (new Set(tri).size < 3) continue;
        const p = tri.map((k) => CON[k]);
        const area = Math.abs((p[1].X - p[0].X) * (p[2].Y - p[0].Y) - (p[2].X - p[0].X) * (p[1].Y - p[0].Y)) / 2;
        if (area >= 1e-3 * MSQ) break;
      }
      const g = fitLS(tri, ERR2);
      const inl = inliersOf(g, ERR2);
      const n = inl.filter(Boolean).length;
      if (!best || n > best.n) {
        best = { g: g, n: n, it: it };
        const w = n / CON.length;
        need = Math.min(10000, Math.ceil(Math.log(1 - 0.999) / Math.log(1 - w * w * w)));
      }
      ITERS.push({ tri: tri, g: g, inl: inl, n: n, best: best.n, need: need });
    }
  }
  let G_FIN = ITERS.reduce((b, x) => (x.n > b.n ? x : b), ITERS[0]).g;
  let INL = inliersOf(G_FIN, ERR2);
  for (let r = 0; r < 3; r++) {
    G_FIN = fitLS(CON.filter((c) => INL[c.k]).map((c) => c.k), ERR2);
    INL = inliersOf(G_FIN, ERR2);
  }
  // the registration error reported for every hole, outliers included
  const RES = CON.map((c) => resOf(G_FIN, c.k, ERR2));
  const statsOf = (axis) => {
    const v = RES.map((r) => r[axis]);
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / (v.length - 1));
    return { mean: m, sd: sd, max: Math.max(...v.map(Math.abs)) };
  };
  const STATS = [statsOf(0), statsOf(1)];
  // the residual's mean per row (x component) and per column, as the report's side profiles show them
  const COLS = Array.from(new Set(CON.map((c) => c.X))).sort((a, b) => a - b);
  const meanOver = (ks, axis) => ks.reduce((s, k) => s + RES[k][axis], 0) / Math.max(1, ks.length);
  const ROW_MEAN = ROWS.map((Y) => meanOver(CON.filter((c) => c.Y === Y).map((c) => c.k), 0));
  const COL_MEAN = COLS.map((X) => meanOver(CON.filter((c) => c.X === X).map((c) => c.k), 0));
