  // ---------- the running example (invented values, computed once at load) ----------
  // Twelve SEM images in three stripes of four, over a square grid of contact holes. Everything the model draws
  // comes from here: an error model made up for the tour, run through simplified versions of the steps the tour
  // explains (least-squares stitching; the moving-window affine, over all stripes and per stripe; and the other
  // method: a drift curve per stripe, then RANSAC with τ = 0.5 nm). Nothing here was measured, and nothing here
  // is the repository's code. The values only place the dots and arrows: the text never quotes them as results
  // (a result of an invented example reads as an accuracy the method reaches, which it does not show).
  // Plain data and pure helpers only (no DOM): the build evaluates this part with the content parts.
  // Units: 1 scene unit = 1.28 µm on the mask, so that an image (2.88 µm) is 2.25 units wide; errors in nm.
  // Design frame (X, Y) is y-up; the 3D view lays it flat with x = X and z = −Y.
  const rng = (seed) => {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  };
  const RND = rng(20261130);
  const gauss = () => Math.sqrt(-2 * Math.log(Math.max(1e-9, RND()))) * Math.cos(2 * Math.PI * RND());
  const TS = 2.25;      // an image's width
  const STEP = 1.8;     // the spacing of image centres: neighbours overlap by 0.45
  const PITCH = 0.3;    // the spacing of the holes
  const CR = 0.07;      // a hole's radius
  const TAU = 0.5;      // RANSAC's threshold, nm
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
  const IA = nearest(1.0, 1.0);    // contact A: in images 6 and 11, a hole made nearly where it should be
  const IB = nearest(-0.5, -1.1);  // contact B: made about 4 nm off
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

  // The error model (nm).
  // What the mask really has (c.m, the registration error the tour is after): a small scatter on every
  // hole, A and B as stated in the tour, and three more holes off by more than a nanometre.
  // What the measurement adds: the SEM's affine error, a drift per stripe along y, the noise of each centre.
  const A_TRUE = [0.32, 0.2];
  const B_TRUE = [3.4, -2.6];
  const OFF = [[IA, A_TRUE], [IB, B_TRUE], [nearest(1.9, -2.3), [-1.3, 1.1]], [nearest(-2.3, 2.0), [0.9, 1.4]], [nearest(0.4, 3.1), [1.2, -0.9]]];
  CON.forEach((c) => { c.m = [0.07 * gauss(), 0.07 * gauss()]; });
  OFF.forEach((q) => { CON[q[0]].m = q[1].slice(); });
  // the holes the example made far off: B and the three others
  const FAR = OFF.slice(1).map((q) => q[0]);
  const AFF = (X, Y) => [1.1 + 0.05 * X - 0.36 * Y, -0.7 + 0.33 * X + 0.3 * Y];
  const DRIFT = [[1.1, 0.55, 0.3], [-1.2, 0.7, 1.2], [1.0, 0.5, -0.6]];
  const driftAt = (s, Y) => {
    const d = DRIFT[s];
    return [d[0] * Math.sin(d[1] * Y + d[2]), 0.5 * d[0] * Math.cos(d[1] * Y + d[2])];
  };
  const NOISE = 0.06;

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
      const o = { t: t.i, c: c.k, e: [c.m[0] + a[0] + d[0] + NOISE * gauss(), c.m[1] + a[1] + d[1] + NOISE * gauss()] };
      o.k = OBS.length;
      OBS.push(o);
      t.obs.push(o.k);
    });
  });
  // Pairs: the same hole in two overlapping images.
  const TIES = [];
  CON.forEach((c) => {
    const os = OBS.filter((o) => o.c === c.k);
    for (let a = 0; a < os.length; a++) for (let b = a + 1; b < os.length; b++) TIES.push([os[a].k, os[b].k]);
  });
  // Stitching: one shift per image (nm) from the pairs given, all at once by least squares, with the mean
  // shift set to zero. val(o) is an observation's SEM − design before the shifts.
  const solveShifts = (val, ties) => {
    const S = TILES.map(() => [0, 0]);
    for (let it = 0; it < 600; it++) {
      TILES.forEach((t) => {
        let sx = 0;
        let sy = 0;
        let n = 0;
        ties.forEach((tie) => {
          const p = OBS[tie[0]];
          const q = OBS[tie[1]];
          if (p.t !== t.i && q.t !== t.i) return;
          const me = p.t === t.i ? p : q;
          const ot = p.t === t.i ? q : p;
          const a = val(me);
          const b = val(ot);
          sx += b[0] + S[ot.t][0] - a[0];
          sy += b[1] + S[ot.t][1] - a[1];
          n++;
        });
        if (n) S[t.i] = [sx / n, sy / n];
      });
      const mx = S.reduce((s, v) => s + v[0], 0) / S.length;
      const my = S.reduce((s, v) => s + v[1], 0) / S.length;
      S.forEach((v) => { v[0] -= mx; v[1] -= my; });
    }
    return S;
  };
  const plus = (a, b) => [a[0] + b[0], a[1] + b[1]];
  const minus = (a, b) => [a[0] - b[0], a[1] - b[1]];
  const nomOf = (o) => minus(o.e, STAGE[o.t]);
  // The stitching the tour shows: every overlap at once.
  const SHIFT = solveShifts(nomOf, TIES);
  // SEM − design of each observation after that stitching (nm)
  const stOf = (o) => plus(nomOf(o), SHIFT[o.t]);
  const obsA = OBS.filter((o) => o.c === IA);

  // Matching and merging: one SEM − design per hole, the mean of its observations.
  const mergeBy = (fn) => CON.map((c) => {
    const os = OBS.filter((o) => o.c === c.k).map(fn);
    return [os.reduce((s, v) => s + v[0], 0) / os.length, os.reduce((s, v) => s + v[1], 0) / os.length];
  });
  const ERR = mergeBy(stOf);
  // the stripe a hole is drawn with (a hole in the overlap of two stripes: the nearer one)
  CON.forEach((c) => { c.s = Math.max(0, Math.min(2, Math.round(c.X / STEP) + 1)); });
  // What it takes to line image 6 up with one neighbour alone (nm): the mean gap of the pairs they share.
  const tugTo = (t, n) => {
    const gaps = TIES.map((tie) => [OBS[tie[0]], OBS[tie[1]]])
      .filter((p) => (p[0].t === t && p[1].t === n) || (p[0].t === n && p[1].t === t))
      .map((p) => (p[0].t === t ? minus(nomOf(p[1]), nomOf(p[0])) : minus(nomOf(p[0]), nomOf(p[1]))));
    return [gaps.reduce((s, v) => s + v[0], 0) / gaps.length, gaps.reduce((s, v) => s + v[1], 0) / gaps.length];
  };
  const TUG_E = tugTo(5, 10);   // image 6 against image 11, its neighbour in the next stripe
  const TUG_S = tugTo(5, 6);    // and against image 7, the one below it in its own stripe

  // ---------- calibration, MaskReg's method: the moving-window affine (spec S8, D36; per stripe D123) ----------
  // Windows of height WIN_H slide along Y in steps of WIN_ST, from the lowest full window to the highest. Each
  // window: a least-squares affine on every hole inside it; each hole is corrected by the window whose centre
  // is nearest to its Y. The repository's defaults are 40 µm and 5 µm; the example's field is under 10 µm tall,
  // so the window and the step are scaled down to it. (The windows are computed below, after the affine helpers.)
  const WIN_H = 2.4;
  const WIN_ST = 0.6;

  // Drift per stripe, in the order the repository takes it (spec, "Drift per stripe in measurement order"):
  // 1. the images are stitched along the order they were taken in only (neighbours in a stripe, and the two
  //    images where one stripe ends and the next begins), because a pair across two stripes mixes two drifts;
  // 2. per stripe, the mean SEM − design per row of its own holes is smoothed by a local straight-line fit,
  //    and one straight line through the rows of all stripes is left for the affine;
  // 3. each stripe's curve minus that line (its bend) is subtracted, and all overlaps are stitched again.
  // The holes the example made far off are left out of the row means, so that the curves show the drift.
  const ORDER_TIES = TIES.filter((tie) => Math.abs(OBS[tie[0]].t - OBS[tie[1]].t) === 1);
  const SHIFT_O = solveShifts(nomOf, ORDER_TIES);
  const ordOf = (o) => plus(nomOf(o), SHIFT_O[o.t]);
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
      const os = OBS.filter((o) => TILES[o.t].s === s && CON[o.c].Y === Y && FAR.indexOf(o.c) < 0).map(ordOf);
      return os.length ? [Y, os.reduce((a, v) => a + v[0], 0) / os.length, os.reduce((a, v) => a + v[1], 0) / os.length] : null;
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
  const unbentOf = (o) => minus(ordOf(o), bendAt(TILES[o.t].s, CON[o.c].Y));
  const SHIFT_2 = solveShifts(unbentOf, TIES);
  const ERR2 = mergeBy((o) => plus(unbentOf(o), SHIFT_2[o.t]));
  // SEM − design of each hole in the stitching along the measurement order, where the drift curves are taken
  const ERR_O = mergeBy(ordOf);

  // ---------- affine helpers ----------
  // The other method's second half is RANSAC on the drift-corrected holes: three holes, the exact affine through
  // them, the holes within τ = 0.5 nm counted; the most counted wins, then least squares on its inliers gives G.
  const solve3 = (M, v) => {
    const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(M);
    return [0, 1, 2].map((c) => det(M.map((row, i) => row.map((x, j) => (j === c ? v[i] : x)))) / D);
  };
  const CX = CON.reduce((s, c) => s + c.X, 0) / CON.length;
  const CY = CON.reduce((s, c) => s + c.Y, 0) / CON.length;
  // an affine as [tx, ax, bx, ty, ay, by]: SEM − design = t + (a, b)·(X − CX, Y − CY)
  const affAt = (g, X, Y) => [g[0] + g[1] * (X - CX) + g[2] * (Y - CY), g[3] + g[4] * (X - CX) + g[5] * (Y - CY)];
  const resOf = (g, k, err) => minus(err[k], affAt(g, CON[k].X, CON[k].Y));
  const inliersOf = (g, err) => CON.map((c) => { const r = resOf(g, c.k, err); return Math.hypot(r[0], r[1]) < TAU; });
  // least squares through points [X, Y, ex, ey]
  const fitPts = (pts) => {
    const N = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const bx = [0, 0, 0];
    const by = [0, 0, 0];
    pts.forEach((p) => {
      const u = [1, p[0] - CX, p[1] - CY];
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) N[i][j] += u[i] * u[j];
        bx[i] += u[i] * p[2];
        by[i] += u[i] * p[3];
      }
    });
    const a = solve3(N, bx);
    const b = solve3(N, by);
    return [a[0], a[1], a[2], b[0], b[1], b[2]];
  };
  const fitLS = (ks, err) => fitPts(ks.map((k) => [CON[k].X, CON[k].Y, err[k][0], err[k][1]]));

  // The moving-window affine on points [X, Y, ex, ey]: the windows' centres, each window's affine, the window
  // that corrects each point (nearest centre) and what is left of each point.
  const winCentres = (ys) => {
    const lo = Math.min(...ys) + WIN_H / 2;
    const hi = Math.max(...ys) - WIN_H / 2;
    if (hi <= lo) return [(Math.min(...ys) + Math.max(...ys)) / 2];
    const out = [];
    for (let c = lo; c < hi - 1e-9; c += WIN_ST) out.push(c);
    out.push(hi);
    return out;
  };
  const movingWindow = (pts) => {
    const centres = winCentres(pts.map((p) => p[1]));
    const fits = centres.map((c) => fitPts(pts.filter((p) => Math.abs(p[1] - c) <= WIN_H / 2 + 1e-9)));
    const win = pts.map((p) => centres.reduce((b, c, i) => (Math.abs(c - p[1]) < Math.abs(centres[b] - p[1]) ? i : b), 0));
    const res = pts.map((p, i) => minus([p[2], p[3]], affAt(fits[win[i]], p[0], p[1])));
    return { centres: centres, fits: fits, win: win, res: res };
  };
  // one window across all stripes, on the merged holes (the default)
  const MW_ALL = movingWindow(CON.map((c) => [c.X, c.Y, ERR[c.k][0], ERR[c.k][1]]));
  // each stripe on its own, on its observations; a hole's value is the mean of its observations' (D123)
  const MW_STR = [0, 1, 2].map((s) => {
    const os = OBS.filter((o) => TILES[o.t].s === s);
    const m = movingWindow(os.map((o) => { const e = stOf(o); return [CON[o.c].X, CON[o.c].Y, e[0], e[1]]; }));
    m.obs = os.map((o) => o.k);
    return m;
  });
  const OBS_RES = [];
  MW_STR.forEach((m) => m.obs.forEach((k, i) => { OBS_RES[k] = m.res[i]; }));
  const RES_ALL = MW_ALL.res;
  // the registration error the tour's result shows: what the per-stripe moving window leaves
  const RES = mergeBy((o) => OBS_RES[o.k]);
  // the window that corrects each hole: across all stripes, and within the stripe it is drawn with
  const WIN_OF = MW_ALL.win;
  const WIN_OF_S = CON.map((c) => {
    const cs = MW_STR[c.s].centres;
    return cs.reduce((b, y, i) => (Math.abs(y - c.Y) < Math.abs(cs[b] - c.Y) ? i : b), 0);
  });
  const MSQ = CON.reduce((s, c) => s + (c.X - CX) * (c.X - CX) + (c.Y - CY) * (c.Y - CY), 0) / CON.length;
  // The samples are drawn with their own seeded generator. The seed was chosen so that the run is short
  // and shows the cases the tour explains: a middling sample, one that holds B, a better one, a good one.
  const SAMPLE_SEED = 83096;
  const PICK = rng(SAMPLE_SEED);
  // the sample the tour shows for "a sample that holds B": the second one is given B as its first hole
  const IT_B = 1;
  const needFor = (n) => {
    const w = n / CON.length;
    return Math.min(10000, Math.max(1, Math.ceil(Math.log(1 - 0.999) / Math.log(1 - w * w * w))));
  };
  const ITERS = [];
  {
    let best = null;
    let need = 10000;
    for (let it = 0; it < 60 && it < need; it++) {
      let tri;
      for (;;) {
        tri = [0, 1, 2].map(() => Math.floor(PICK() * CON.length));
        if (it === IT_B) tri[0] = IB;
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
        need = needFor(n);
      }
      ITERS.push({ tri: tri, g: g, inl: inl, n: n, best: best.n, need: need });
    }
  }
  // the best sample, where the sampling stops
  const BEST = ITERS.reduce((b, x, i) => (x.n > ITERS[b].n ? i : b), 0);
  let G_FIN = ITERS[BEST].g;
  let INL = inliersOf(G_FIN, ERR2);
  for (let r = 0; r < 3; r++) {
    G_FIN = fitLS(CON.filter((c) => INL[c.k]).map((c) => c.k), ERR2);
    INL = inliersOf(G_FIN, ERR2);
  }
  const N_IN = INL.filter(Boolean).length;
  // what that method leaves for every hole, outliers included
  const RES_R = CON.map((c) => resOf(G_FIN, c.k, ERR2));
  // The displacements the calibration plate can draw, by name: SEM − design of every hole (nm) as stitched,
  // after the window across all stripes, after the windows per stripe; and for the other method, as stitched
  // along the measurement order and after the drift step (RANSAC's affine is taken off that one while it runs).
  const DISP = { raw: ERR, mwAll: RES_ALL, mwPer: RES, ord: ERR_O, err2: ERR2 };
  // the result's mean per row (x component) and per column, as the report's side profiles show them
  const COLS = Array.from(new Set(CON.map((c) => c.X))).sort((a, b) => a - b);
  const meanOver = (ks, axis) => ks.reduce((s, k) => s + RES[k][axis], 0) / Math.max(1, ks.length);
  const ROW_MEAN = ROWS.map((Y) => meanOver(CON.filter((c) => c.Y === Y).map((c) => c.k), 0));
  const COL_MEAN = COLS.map((X) => meanOver(CON.filter((c) => c.X === X).map((c) => c.k), 0));

  // ---------- the counts the sentences quote ----------
  // Only counts of what the model draws (images, holes, the holes that agree with a RANSAC sample): a reader can
  // see them on the screen. No error of the example is quoted in nm: it would read as a measured accuracy.
  const len = (v) => Math.hypot(v[0], v[1]);
  const NUM = {
    images: TILES.length,
    holes: CON.length,
    inl: N_IN, outl: CON.length - N_IN,
    samples: ITERS.length,
    counts: ITERS.map((x) => x.n),
    windows: MW_ALL.centres.length
  };
