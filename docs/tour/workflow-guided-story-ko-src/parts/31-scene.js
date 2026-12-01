    // ---------- 2 and 3. the images laid at their recorded places, then stitched ----------
    // An image is its frame, a faint fill and the centres it measured, coloured by image (neighbours differ).
    const HUE = TILES.map((t) => new T.Color((t.s + t.r) % 2 ? '#FF9BCB' : '#F2C265'));
    const MINT = new T.Color('#7FE0B0');
    const FSEG = 8;
    const tileSet = (lv, grp) => {
      const frameMat = [lineMat(grp, lv, 0xf2c265, 0.9), lineMat(grp, lv, 0xff9bcb, 0.9)];
      const fillMat = [glow(grp, lv, 0xf2c265, 0.06), glow(grp, lv, 0xff9bcb, 0.06)];
      const set = {
        frames: TILES.map((t) => liveLine(4 * FSEG, frameMat[(t.s + t.r) % 2], false, true)),
        fills: TILES.map((t) => {
          const m = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), fillMat[(t.s + t.r) % 2]);
          scene.add(m);
          return m;
        }),
        dots: inst(discGeo(0.028, 14), basic(grp, lv), OBS.length),
        // each hole's outline as its image saw it: in an overlap the same hole shows as two outlines
        outs: inst(ringGeo(CR - 0.009, CR), basic(grp, lv, { transparent: true, depthWrite: false }), OBS.length),
        ties: liveLine(TIES.length * 2, lineMat(grp, lv, 0xffffff, 0.85), true),
        tieMat: null,
        lv: lv
      };
      set.tieMat = set.ties.material;
      OBS.forEach((o) => { set.dots.setColorAt(o.k, HUE[o.t]); set.outs.setColorAt(o.k, HUE[o.t]); });
      return set;
    };
    const NOM = tileSet(2, 'nominal');
    const STI = tileSet(3, 'stitched');
    // The overlaps of neighbouring images, as bands: those of two images taken one after the other (which the
    // stitching in measurement order uses first) and the others.
    const stripMat = glow('nominal', 2, 0xffe2a0, 0.22);
    const stripOrdMat = glow('nominal', 2, 0x8fd3ff, 0.3);
    TILES.forEach((a) => TILES.forEach((b) => {
      if (b.i <= a.i || Math.abs(a.X - b.X) + Math.abs(a.Y - b.Y) > STEP + 0.01) return;
      const x0 = Math.max(a.X, b.X) - TS / 2;
      const x1 = Math.min(a.X, b.X) + TS / 2;
      const y0 = Math.max(a.Y, b.Y) - TS / 2;
      const y1 = Math.min(a.Y, b.Y) + TS / 2;
      const ord = b.i - a.i === 1;
      // an overlap between consecutive images is drawn twice: once with each material
      [stripMat].concat(ord ? [stripOrdMat] : []).forEach((mat, j) => {
        const m = new T.Mesh(flatGeo(new T.PlaneGeometry(x1 - x0, y1 - y0)), mat);
        m.position.copy(at((x0 + x1) / 2, (y0 + y1) / 2, 2, 0.003 + j * 0.0006));
        scene.add(m);
      });
    }));
    // the order the images were taken in, on this plate too
    const path2Mat = lineMat('nominal', 2, 0x8fd3ff, 0.95);
    const path2 = staticLine(TILES.map((t) => at(t.X, t.Y, 2, 0.02)), path2Mat);
    // the two places contact A was seen in, ringed
    const ringAMat = basic('nominal', 2, { color: 0xffd36e, transparent: true, depthWrite: false });
    const ringA2 = inst(ringGeo(0.04, 0.05), ringAMat, 2);
    const ringA3Mat = basic('stitched', 3, { color: 0xffd36e, transparent: true, depthWrite: false });
    const ringA3 = inst(ringGeo(0.04, 0.05), ringA3Mat, 2);
    // the images' shifts on the stitched plate, as arrows from the images' centres
    const shiftMat = basic('stitched', 3, { color: 0xf2f4f8, transparent: true, depthWrite: false });
    const shiftArr = arrowSet(TILES.length, shiftMat, 0.05, 0.19);
    // the image held still when one image fixes the common shift, ringed
    const fixMat = basic('stitched', 3, { color: 0xffd36e, transparent: true, depthWrite: false });
    const fixRing = new T.Mesh(ringGeo(0.2, 0.25), fixMat);
    fixRing.position.copy(at(TILES[0].X, TILES[0].Y, 3, 0.032));
    scene.add(fixRing);
    anc('fix0', at(TILES[0].X + 0.25, TILES[0].Y, 3, 0.03));
    // The distortion every image shares, as arrows over one image's frame (where the twelve are laid on top of
    // each other, at the plate's east side): how far each place in the image is pushed, drawn larger.
    const STACK_X = 1.7;
    const WN = 7;
    const warpMat = basic('stitched', 3, { color: 0xffb46e, transparent: true, depthWrite: false });
    const warpArr = arrowSet(WN * WN, warpMat, 0.022, 0.07);
    anc('stackE', at(STACK_X + TS / 2 + 0.05, 0, 3, 0.02));
    anc('stackN', at(STACK_X, TS / 2 + 0.05, 3, 0.02));
    anc('stN', at(0, MOS.y1, 3, 0.02));
    // inside images 6 and 11, either side of the overlap where A lies (in the close view of it)
    anc('nom6', at(AX - 0.42, AY + 0.3, 2, 0));
    anc('nom10', at(AX + 0.48, AY + 0.3, 2, 0));
    // the overlap of images 6 and 11: its east edge and its top; an overlap of two images taken one after the
    // other (11 and 12) and one that is not (7 and 10); the image being tried at a shift
    anc('ovE', at(T5.X + TS / 2, T5.Y, 2, 0));
    anc('ovN', at(T5.X + STEP / 2, T5.Y + TS / 2, 2, 0));
    anc('ordStrip', at(TILES[10].X + TS / 2, TILES[10].Y + STEP / 2, 2, 0.01));
    anc('othStrip', at(TILES[6].X + TS / 2, TILES[6].Y, 2, 0.01));
    ancFn('tryN', () => { const c = centreNom(TILES[clamp(S.tryI, 0, TILES.length - 1)]); return at(c[0], c[1] + TS / 2, 2, 0.02); });
    // image 6 outlined in white while the tour moves it alone, and the two neighbours it is pulled between
    const hi6Mat = lineMat('stitched', 3, 0xffffff, 1);
    const hi6 = liveLine(4, hi6Mat, false, true);
    anc('st6', at(T5.X, T5.Y, 3, 0.02));
    anc('st6E', at(T5.X + TS / 2, T5.Y, 3, 0.02));
    anc('st6NE', at(T5.X + TS / 2 - 0.22, T5.Y + TS / 2, 3, 0.02));
    anc('st6S', at(T5.X, T5.Y - TS / 2, 3, 0.02));
    anc('st10', at(TILES[10].X + 0.5, TILES[10].Y + 0.4, 3, 0.02));
    anc('st7', at(TILES[6].X - 0.3, TILES[6].Y - 0.3, 3, 0.02));
    [0, 1, 2].forEach((s) => anc('stS' + s, at((s - 1) * STEP, MOS.y1, 3, 0.02)));

    // ---------- 4. the design ----------
    const desMat = basic('design', 4, { color: 0x6cc8ff });
    const des4 = inst(octGeo, desMat, CON.length);
    CON.forEach((c) => putInst(des4, c.k, c.X, LVY(4) + TOP + 0.004, -c.Y, 1));
    const fileMat = dashMat('design', 4, 0x6cc8ff, 0.55, 0.12);
    TILES.forEach((t) => {
      const ln = new T.LineLoop(new T.BufferGeometry().setFromPoints(rectPts(t.X - TS / 2, -t.Y - TS / 2, t.X + TS / 2, -t.Y + TS / 2, LVY(4) + TOP + 0.006)), fileMat);
      ln.computeLineDistances();
      scene.add(ln);
    });
    // contact A as the file stores it: trapezoids, merged into one shape whose area centroid is A's place
    const R8 = CR;
    const c22 = Math.cos(Math.PI / 8) * R8;
    const s22 = Math.sin(Math.PI / 8) * R8;
    const c67 = Math.cos(3 * Math.PI / 8) * R8;
    const s67 = Math.sin(3 * Math.PI / 8) * R8;
    const piece = (pts) => { const s = new T.Shape(); pts.forEach((p, i) => (i ? s.lineTo(p[0], p[1]) : s.moveTo(p[0], p[1]))); return flatGeo(new T.ShapeGeometry(s)); };
    const fracMats = [0x9fdcff, 0x6cc8ff, 0x4aa8e0].map((c) => basic('design', 4, { color: c }));
    const fracs = [
      piece([[c22, s22], [c67, s67], [-c67, s67], [-c22, s22]]),
      piece([[c22, -s22], [c22, s22], [-c22, s22], [-c22, -s22]]),
      piece([[c22, -s22], [-c22, -s22], [-c67, -s67], [c67, -s67]])
    ].map((geo, i) => {
      const m = new T.Mesh(geo, fracMats[i]);
      scene.add(m);
      return m;
    });
    const centMat = basic('design', 4, { color: 0xffffff });
    const cent = new T.Mesh(discGeo(0.009, 16), centMat);
    cent.position.copy(at(AX, AY, 4, 0.012));
    scene.add(cent);
    anc('desA', at(AX + CR, AY, 4, 0.006));
    // an image whose file draws the area around the holes (tone reversed)
    const REV = TILES[2];
    const toneMat = basic('design', 4, {
      transparent: true, depthWrite: false,
      map: canvasTex(256, 256, (ctx, w, h) => {
        ctx.fillStyle = 'rgba(108,200,255,0.75)';
        ctx.fillRect(0, 0, w, h);
        ctx.globalCompositeOperation = 'destination-out';
        const sx = w / TS;
        CON.forEach((c) => {
          if (!inTile(REV, c.X, c.Y, CR)) return;
          ctx.beginPath();
          ctx.arc((c.X - REV.X + TS / 2) * sx, (REV.Y + TS / 2 - c.Y) * sx, CR * sx * 1.05, 0, Math.PI * 2);
          ctx.fill();
        });
      })
    });
    const tone = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), toneMat);
    tone.position.copy(at(REV.X, REV.Y, 4, 0.01));
    scene.add(tone);
    anc('revT', at(REV.X + TS / 2, REV.Y, 4, 0.01));

    // ---------- 5. SEM and design paired ----------
    const des5 = inst(octGeo, basic('pairs', 5, { color: 0x6cc8ff, transparent: true, opacity: 0.45, depthWrite: false }), CON.length);
    CON.forEach((c) => putInst(des5, c.k, c.X, LVY(5) + TOP + 0.003, -c.Y, 1));
    const sem5 = inst(discGeo(0.026, 14), basic('pairs', 5, { color: 0x7fe0b0 }), OBS.length);
    const arr5 = arrowSet(CON.length, basic('pairs', 5, { color: 0xffb46e }), 0.011, 0.04);
    const link5 = liveLine(OBS.length * 2, lineMat('pairs', 5, 0xffffff, 0.8), true);
    // A and B are ringed wherever the tour names them: gold for A, red for B
    const markOn = (lv, grp) => {
      const mA = basic(grp, lv, { color: 0xffd36e, transparent: true, depthWrite: false });
      const mB = basic(grp, lv, { color: 0xff6b6b, transparent: true, depthWrite: false });
      const a = new T.Mesh(ringGeo(0.088, 0.108), mA);
      const b = new T.Mesh(ringGeo(0.088, 0.108), mB);
      a.position.copy(at(AX, AY, lv, 0.014));
      b.position.copy(at(BX, BY, lv, 0.014));
      scene.add(a);
      scene.add(b);
      return { a: a, b: b, mA: mA, mB: mB };
    };
    const mark5 = markOn(5, 'pairs');
    anc('parA', at(AX + 0.11, AY, 5, 0.01));
    anc('parB', at(BX - 0.11, BY, 5, 0.01));

    // ---------- 6. calibration: SEM − design of every hole, as a dot off its design place ----------
    // A hole's design place is a small blue mark. Its SEM centre is a dot, off the mark by the hole's SEM − design
    // (drawn far larger than life), with a tail back to the mark. The director chooses which of the example's
    // displacements the dots show (DISP) and how far a method has been applied. Lines through the dots of each
    // column show what the holes share: a slant or a stretch where the whole coordinate is off, a bend where it
    // drifted. The methods bring their own parts: the moving window (its band, the strip it corrects, its fitted
    // affine as an outline pushed out of shape), the drift fences per stripe, RANSAC's sample and 0.5 nm circles.
    const y6 = LVY(6) + TOP;
    const des6Mat = basic('calib', 6, { color: 0x6cc8ff, transparent: true, depthWrite: false });
    const des6 = inst(discGeo(0.021, 12), des6Mat, CON.length);
    CON.forEach((c) => putInst(des6, c.k, c.X, y6 + 0.004, -c.Y, 1));
    const tauMat = basic('calib', 6, { color: 0x6cc8ff, transparent: true, opacity: 0.85, depthWrite: false });
    const tau7 = inst(ringGeo(TAU * K7 - 0.011, TAU * K7), tauMat, CON.length);
    CON.forEach((c) => putInst(tau7, c.k, c.X, y6 + 0.004, -c.Y, 1));
    const pts7Mat = basic('calib', 6);
    const pts7 = inst(discGeo(0.03, 14), pts7Mat, CON.length);
    const tailMat = lineMat('calib', 6, 0xffb46e, 0.75);
    const tail7 = liveLine(CON.length * 2, tailMat, true);
    const pos7 = new Float32Array(CON.length * 2);   // where each dot is this frame (X, Y)
    CON.forEach((c) => { pos7[c.k * 2] = c.X; pos7[c.k * 2 + 1] = c.Y; });
    // the columns: every pair of holes one above the other
    const colOf = (X) => CON.filter((c) => c.X === X).sort((a, b) => a.Y - b.Y).map((c) => c.k);
    const COLSEG = [];
    COLS.forEach((X) => { const ks = colOf(X); for (let i = 0; i < ks.length - 1; i++) COLSEG.push([ks[i], ks[i + 1]]); });
    const colLineMat = lineMat('calib', 6, 0xd6d0ff, 0.7);
    const colLines = liveLine(COLSEG.length * 2, colLineMat, true);
    // a straight rule beside one column of each stripe, from its lowest hole to its highest
    const RULE_X = [-1.7, 0.1, 2.2];   // columns that hold none of the holes the example made far off
    const RULER = RULE_X.map((X) => { const ks = colOf(X); return [ks[0], ks[ks.length - 1], ks]; });
    const rulerMat = dashMat('calib', 6, 0xffffff, 0.9, 0.09);
    const rulers = RULER.map(() => liveLine(2, rulerMat, false));
    // the same three columns drawn bold in their stripe's colour
    const FCOL = [0xa99bff, 0x8fd3ff, 0xf2a65a];
    const hotColMats = FCOL.map((c) => lineMat('calib', 6, c, 1));
    const hotCols = RULER.map((r, s) => liveLine(r[2].length, hotColMats[s], false));
    // The bold column the window's straight piece (the chord) is drawn on: the third stripe's, at the east of the
    // plate, so that the note stands beside it with the whole plate in view to its west.
    const CHORD_COL = 2;
    // beside that column, half-way up; and the middle of the plate's near edge (for words about the whole)
    anc('colE', at(RULE_X[CHORD_COL] + 0.32, 0.3, 6, 0.012));
    anc('caS', at(0, MOS.y0, 6, 0.012));
    ancFn('rule2', () => { const ks = RULER[2][2]; const k = ks[Math.floor(ks.length * 0.62)]; return at(pos7[k * 2] + 0.04, pos7[k * 2 + 1], 6, 0.012); });
    ancFn('rule0', () => { const ks = RULER[0][2]; const k = ks[Math.floor(ks.length * 0.3)]; return at(pos7[k * 2] - 0.04, pos7[k * 2 + 1], 6, 0.012); });
    // the film: a grid bent as one affine bends the coordinates
    const GX = [];
    for (let x = -3; x <= 3.001; x += 0.6) GX.push(x);
    const GY = [];
    for (let y = -3.9; y <= 3.901; y += 0.6) GY.push(y);
    const gridMat = lineMat('calib', 6, 0x8fd3ff, 0.55);
    const grid = liveLine((GX.length + GY.length) * 2, gridMat, true);
    // the stripes: a tint each, and the order each was taken in as an arrow along it
    const stripeBandMats = FCOL.map((c) => glow('calib', 6, c, 0.07));
    [0, 1, 2].forEach((s) => {
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, MOS.y1 - MOS.y0)), stripeBandMats[s]);
      m.position.copy(at((s - 1) * STEP, 0, 6, 0.003 + s * 0.0005));
      scene.add(m);
      anc('st6S' + s, at((s - 1) * STEP, MOS.y1, 6, 0.02));
    });
    const timeMat = basic('calib', 6, { color: 0xf2f4f8, transparent: true, depthWrite: false });
    const timeArr = arrowSet(3, timeMat, 0.05, 0.24);

    // --- the moving window: up to three (one per stripe), or one across all stripes ---
    const winMat = glow('calib', 6, 0x8fd3ff, 0.14);
    const winEdgeMat = lineMat('calib', 6, 0x8fd3ff, 0.95);
    const midMat = glow('calib', 6, 0x7fe0b0, 0.2);
    const midEdgeMat = lineMat('calib', 6, 0x7fe0b0, 0.9);
    const filmMat = lineMat('calib', 6, 0xffd36e, 1);
    const wins = [0, 1, 2].map(() => {
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(1, 1)), winMat);
      scene.add(m);
      const mid = new T.Mesh(flatGeo(new T.PlaneGeometry(1, 1)), midMat);
      scene.add(mid);
      // film: the window's outline and its two middle lines, moved as the window's affine moves them
      return { m: m, e: liveLine(4, winEdgeMat, false, true), mid: mid, midE: liveLine(4, midEdgeMat, false, true), film: liveLine(12, filmMat, true) };
    });
    // where each window is this frame (set by apply), for the labels
    const WINR = [0, 1, 2].map(() => ({ cx: 0, cy: 0, wx: 1, h: WIN_H, m0: 0, m1: 0 }));
    ancFn('winE', () => at(WINR[0].cx + WINR[0].wx / 2, WINR[0].cy, 6, 0.01));
    ancFn('winN', () => at(WINR[0].cx - WINR[0].wx * 0.2, WINR[0].cy + WINR[0].h / 2, 6, 0.01));
    ancFn('winS', () => at(WINR[0].cx + WINR[0].wx * 0.2, WINR[0].cy - WINR[0].h / 2, 6, 0.01));
    ancFn('midW', () => at(WINR[0].cx - WINR[0].wx / 2, (WINR[0].m0 + WINR[0].m1) / 2, 6, 0.01));
    ancFn('midE', () => at(WINR[0].cx + WINR[0].wx / 2, (WINR[0].m0 + WINR[0].m1) / 2, 6, 0.01));
    ancFn('win1N', () => at(WINR[1].cx, WINR[1].cy + WINR[1].h / 2, 6, 0.01));
    ancFn('win2N', () => at(WINR[2].cx, WINR[2].cy + WINR[2].h / 2, 6, 0.01));
    // the middle of the top edge of the first window's affine outline (the film piece), as it is drawn now
    ancFn('filmN', () => { const p = wins[0].film.geometry.attributes.position.array; return V((p[12] + p[15]) / 2, y6 + 0.014, (p[14] + p[17]) / 2); });
    // the straight piece a window's affine makes of one column, over the bent column itself
    const chordMat = lineMat('calib', 6, 0xffd36e, 1);
    const chord = liveLine(2, chordMat, false);
    ancFn('chordE', () => { const p = chord.geometry.attributes.position.array; return V((p[0] + p[3]) / 2 + 0.03, y6 + 0.012, (p[2] + p[5]) / 2); });

    // --- the other method, first half: the drift fences, per stripe the row means of dx along y ---
    const FB = 0.9;   // the fences' zero line, above the plate
    const fenceSets = FENCE.map((f, s) => {
      const n = f.rows.length;
      const ribGeo = new T.BufferGeometry();
      ribGeo.setAttribute('position', new T.BufferAttribute(new Float32Array(n * 2 * 3), 3));
      const idx = [];
      for (let i = 0; i < n - 1; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
      ribGeo.setIndex(idx);
      const rib = new T.Mesh(ribGeo, glow('calib', 6, FCOL[s], 0.22));
      rib.frustumCulled = false;
      scene.add(rib);
      const curve = liveLine(n, lineMat('calib', 6, FCOL[s], 1), false);
      const base = staticLine([at((s - 1) * STEP, f.rows[0][0], 6, FB), at((s - 1) * STEP, f.rows[n - 1][0], 6, FB)], lineMat('calib', 6, 0x6b7586, 0.8));
      const line = staticLine(f.rows.map((r) => at((s - 1) * STEP, r[0], 6, FB + KD * (LINE_X[0] + LINE_X[1] * r[0]))), dashMat('calib', 6, 0xffffff, 0.75, 0.1));
      // posts at the two ends, so that a fence reads as standing on the plate
      const posts = staticLine([at((s - 1) * STEP, f.rows[0][0], 6, 0), at((s - 1) * STEP, f.rows[0][0], 6, FB + 0.8), at((s - 1) * STEP, f.rows[n - 1][0], 6, FB + 0.8), at((s - 1) * STEP, f.rows[n - 1][0], 6, 0)], lineMat('calib', 6, 0x4a5366, 0.8));
      // the fence's far end (beside the note in the side view) and its near end (where its name stands clear)
      anc('fenceS' + s, at((s - 1) * STEP, f.rows[n - 1][0], 6, FB + 0.8));
      anc('fenceW' + s, at((s - 1) * STEP, f.rows[0][0], 6, FB + 0.8));
      return { rib: rib, curve: curve, base: base, line: line, posts: posts, n: n };
    });
    // fence 2's widest bend, where the note about bends points
    {
      const f = FENCE[2];
      let k = 0;
      f.curve.forEach((q, i) => { if (Math.abs(q[1] - (LINE_X[0] + LINE_X[1] * q[0])) > Math.abs(f.curve[k][1] - (LINE_X[0] + LINE_X[1] * f.curve[k][0]))) k = i; });
      ancFn('fence2', () => at(STEP, f.curve[k][0], 6, FB + KD * lerp(f.curve[k][1], LINE_X[0] + LINE_X[1] * f.curve[k][0], S.subT)));
    }
    // one row of one stripe: its band, the mean of its holes' differences as an arrow, and the post that mean
    // becomes on the stripe's fence
    const ROW_S = 2;
    // a row near the far end of the stripe, which is the near side of the note in the fences' side view
    const ROW_I = Math.floor(FENCE[ROW_S].rows.length * 0.82);
    const ROW_Y = FENCE[ROW_S].rows[ROW_I][0];
    const rowBandMat = glow('calib', 6, 0xffffff, 0.22);
    const rowBand = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, PITCH * 0.8)), rowBandMat);
    rowBand.position.copy(at((ROW_S - 1) * STEP, ROW_Y, 6, 0.005));
    scene.add(rowBand);
    const rowArrMat = basic('calib', 6, { color: 0xffffff, transparent: true, depthWrite: false });
    const rowArr = arrowSet(1, rowArrMat, 0.035, 0.1);
    const rowPostMat = lineMat('calib', 6, 0xffffff, 1);
    const rowPost = liveLine(2, rowPostMat, false);
    anc('rowE', at((ROW_S - 1) * STEP + TS / 2, ROW_Y, 6, 0.01));
    ancFn('rowTop', () => at((ROW_S - 1) * STEP, ROW_Y, 6, FB + KD * FENCE[ROW_S].rows[ROW_I][1] * S.rowPostK));

    // --- the other method, second half: RANSAC ---
    // A dot inside its hole's 0.5 nm circle agrees with the affine being tried.
    const triMat = lineMat('calib', 6, 0xffd36e, 1);
    const triLine = liveLine(3, triMat, false, true);
    const triRingMat = basic('calib', 6, { color: 0xffd36e, transparent: true, depthWrite: false });
    const triRings = inst(ringGeo(0.055, 0.075), triRingMat, 3);
    // B's dot (red ring), where the tour names it
    const bRingMat = basic('calib', 6, { color: 0xff6b6b, transparent: true, depthWrite: false });
    const bRing = new T.Mesh(ringGeo(0.06, 0.08), bRingMat);
    scene.add(bRing);
    ancFn('caB', () => at(pos7[IB * 2] + 0.08, pos7[IB * 2 + 1], 6, 0.01));
    anc('caNE', at(MOS.x1 - 0.6, MOS.y1, 6, 0.01));
    anc('caN', at(0, MOS.y1, 6, 0.01));
    ancFn('tri', () => {
      const tri = S.degK > 0 ? DEGEN : ITERS[clamp(S.iter, 0, ITERS.length - 1)].tri;
      const c = tri.map((k) => CON[k]);
      // the corner furthest east, where the note beside the plate is nearest
      const e = c.reduce((b, q) => (q.X > b.X ? q : b), c[0]);
      return at(e.X + 0.08, e.Y, 6, 0.01);
    });

    // ---------- 7. the report ----------
    const y8 = LVY(7) + TOP;
    const heatGeo = flatGeo(new T.PlaneGeometry(PITCH * 0.92, PITCH * 0.92));
    const heat = inst(heatGeo, basic('report', 7), CON.length);
    CON.forEach((c) => putInst(heat, c.k, c.X, y8 + 0.003, -c.Y, 1));
    const arr8 = arrowSet(CON.length, basic('report', 7), 0.012, 0.05);
    const dot8 = inst(discGeo(0.022, 12), basic('report', 7, { color: 0xc7ccd6 }), CON.length);
    CON.forEach((c) => putInst(dot8, c.k, c.X, y8 + 0.006, -c.Y, 1));
    // the grid average: squares of several pitches, each one colour
    const CELL = 0.9;
    const cells = [];
    for (let y = MOS.y0; y < MOS.y1 - 0.01; y += CELL) {
      for (let x = MOS.x0; x < MOS.x1 - 0.01; x += CELL) {
        const ks = CON.filter((c) => c.X >= x && c.X < x + CELL && c.Y >= y && c.Y < y + CELL).map((c) => c.k);
        if (ks.length) cells.push({ x: x + CELL / 2, y: y + CELL / 2, v: ks.reduce((s, k) => s + RES[k][0], 0) / ks.length });
      }
    }
    const cellMesh = inst(flatGeo(new T.PlaneGeometry(CELL * 0.96, CELL * 0.96)), basic('report', 7), cells.length);
    cells.forEach((c, i) => putInst(cellMesh, i, c.x, y8 + 0.005, -c.y, 1));
    // side profiles: the row means on a board along the east edge, the column means along the south edge
    const WALL_H = 1.3;
    const boardMat = glow('report', 7, 0x8fd3ff, 0.06);
    const rowBoard = new T.Mesh(new T.PlaneGeometry(MOS.y1 - MOS.y0 + 0.3, WALL_H), boardMat);
    rowBoard.rotation.y = Math.PI / 2;
    rowBoard.position.set(MOS.x1 + 0.45, y8 + WALL_H / 2, 0);
    scene.add(rowBoard);
    const colBoard = new T.Mesh(new T.PlaneGeometry(MOS.x1 - MOS.x0 + 0.3, WALL_H), boardMat);
    colBoard.position.set(0, y8 + WALL_H / 2, -MOS.y0 + 0.45);
    scene.add(colBoard);
    const profMat = lineMat('report', 7, 0xffd36e, 1);
    const zeroMat = lineMat('report', 7, 0x6b7586, 0.9);
    const rowProf = staticLine(ROWS.map((Y, i) => V(MOS.x1 + 0.45, y8 + WALL_H / 2 + KW * ROW_MEAN[i], -Y)), profMat);
    const colProf = staticLine(COLS.map((X, i) => V(X, y8 + WALL_H / 2 + KW * COL_MEAN[i], -MOS.y0 + 0.45)), profMat);
    const rowZero = staticLine([V(MOS.x1 + 0.45, y8 + WALL_H / 2, -MOS.y0), V(MOS.x1 + 0.45, y8 + WALL_H / 2, -MOS.y1)], zeroMat);
    const colZero = staticLine([V(MOS.x0, y8 + WALL_H / 2, -MOS.y0 + 0.45), V(MOS.x1, y8 + WALL_H / 2, -MOS.y0 + 0.45)], zeroMat);
    const walls = [rowBoard, colBoard, rowProf, colProf, rowZero, colZero];
    // the range of the row means, as the result view measures it: a line at their largest and one at their
    // smallest, and the two rows where they are
    const rowHi = ROW_MEAN.indexOf(Math.max(...ROW_MEAN));
    const rowLo = ROW_MEAN.indexOf(Math.min(...ROW_MEAN));
    const rangeMat = dashMat('report', 7, 0xf2f4f8, 0.95, 0.12);
    const rangePts = [];
    [rowHi, rowLo].forEach((i) => rangePts.push(V(MOS.x1 + 0.45, y8 + WALL_H / 2 + KW * ROW_MEAN[i], -MOS.y0), V(MOS.x1 + 0.45, y8 + WALL_H / 2 + KW * ROW_MEAN[i], -MOS.y1)));
    staticSegs(rangePts, rangeMat);
    const rangeDotMat = basic('report', 7, { color: 0xf2f4f8, transparent: true, depthWrite: false });
    const rangeDots = [rowHi, rowLo].map((i) => {
      const m = new T.Mesh(new T.CircleGeometry(0.07, 20), rangeDotMat);
      m.rotation.y = Math.PI / 2;
      m.position.set(MOS.x1 + 0.455, y8 + WALL_H / 2 + KW * ROW_MEAN[i], -ROWS[i]);
      scene.add(m);
      return m;
    });
    anc('rangeHi', V(MOS.x1 + 0.45, y8 + WALL_H / 2 + KW * ROW_MEAN[rowHi], -ROWS[rowHi]));
    anc('rangeLo', V(MOS.x1 + 0.45, y8 + WALL_H / 2 + KW * ROW_MEAN[rowLo], -ROWS[rowLo]));
    anc('rowWall', V(MOS.x1 + 0.45, y8 + WALL_H, -3.8));
    anc('colWall', V(1.2, y8, -MOS.y0 + 0.45));
    const mark8 = markOn(7, 'report');
    anc('reA', at(AX + 0.11, AY, 7, 0.01));
    anc('reN', at(0, MOS.y1, 7, 0.01));
    // the tip of B's arrow, and B's design place
    anc('reB', at(BX + KR * RES[IB][0], BY + KR * RES[IB][1], 7, 0.01));
    anc('reB0', at(BX - 0.11, BY, 7, 0.01));

    // ---------- the lanes of contact A (gold) and contact B (red) up the stack ----------
    // A is in two images, so its lane forks on the images' plate; B is in one.
    const TOPLV = NLV - 1;
    const laneMat = dashMat('laneA', -1, 0xffd36e, 0.9, 0.09);
    const lanePts = [at(AX, AY, 0, 0.02), at(A1[0], A1[1], 1, 0.02), at(AX, AY, 0, 0.02), at(A1b[0], A1b[1], 1, 0.02),
      at(A1[0], A1[1], 1, 0.02), at(AX, AY, 2, 0.02), at(A1b[0], A1b[1], 1, 0.02), at(AX, AY, 2, 0.02),
      at(AX, AY, 2, 0.02), at(AX, AY, TOPLV, 0.6)];
    const lane = new T.LineSegments(new T.BufferGeometry().setFromPoints(lanePts), laneMat);
    lane.computeLineDistances();
    scene.add(lane);
    const upper = [];
    for (let k = 2; k <= TOPLV; k++) upper.push(k);
    const laneRingMat = basic('laneA', -1, { color: 0xffd36e, transparent: true, depthWrite: false });
    const laneRingPos = [[AX, AY, 0], [A1[0], A1[1], 1], [A1b[0], A1b[1], 1]].concat(upper.map((k) => [AX, AY, k]));
    const laneRings = inst(ringGeo(0.1, 0.13), laneRingMat, laneRingPos.length);
    laneRingPos.forEach((p, i) => putInst(laneRings, i, p[0], LVY(p[2]) + TOP + 0.02, -p[1], 1));
    const laneBMat = dashMat('laneA', -1, 0xff6b6b, 0.9, 0.09);
    const laneBPts = [at(BX, BY, 0, 0.02), at(B1[0], B1[1], 1, 0.02), at(B1[0], B1[1], 1, 0.02), at(BX, BY, 2, 0.02),
      at(BX, BY, 2, 0.02), at(BX, BY, TOPLV, 0.6)];
    const laneB = new T.LineSegments(new T.BufferGeometry().setFromPoints(laneBPts), laneBMat);
    laneB.computeLineDistances();
    scene.add(laneB);
    const laneBRingMat = basic('laneA', -1, { color: 0xff6b6b, transparent: true, depthWrite: false });
    const laneBRingPos = [[BX, BY, 0], [B1[0], B1[1], 1]].concat(upper.map((k) => [BX, BY, k]));
    const laneBRings = inst(ringGeo(0.1, 0.13), laneBRingMat, laneBRingPos.length);
    laneBRingPos.forEach((p, i) => putInst(laneBRings, i, p[0], LVY(p[2]) + TOP + 0.02, -p[1], 1));
    anc('laneA0', at(AX + 0.13, AY, 0, 0.02));
    anc('laneB0', at(BX - 0.13, BY, 0, 0.02));
    anc('laneA8', at(AX + 0.13, AY, TOPLV, 0.6));
    anc('laneB8', at(BX - 0.13, BY, TOPLV, 0.6));

    // ---------- pick regions (invisible; a click opens the level's chapter) and the hover outline ----------
    // One region per plate; a plate faded out (above the subject) cannot be picked, so that a click on the
    // subject seen from above reaches it.
    const pickList = [];
    const proxyMat = new T.MeshBasicMaterial();
    const proxy = (part, x, y, w, h, d, z, when) => {
      const m = new T.Mesh(new T.BoxGeometry(w, h, d), proxyMat);
      m.position.set(x, y, z || 0);
      m.visible = false;
      m.userData.part = part;
      m.userData.size = [w, h, d];
      m.userData.when = when || null;
      scene.add(m);
      pickList.push(m);
    };
    PLACES.forEach((p, k) => proxy(p, 0, LVY(k) + (k >= 6 ? 0.6 : 0.15), PW, k >= 6 ? 1.5 : 0.5, PD, 0, () => lvF[k] > 0.3));
    const hlBox = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(1, 1, 1)), new T.LineBasicMaterial({ color: 0xd6d0ff, transparent: true, opacity: 0.5, depthTest: false }));
    hlBox.visible = false;
    hlBox.renderOrder = 10;
    scene.add(hlBox);
