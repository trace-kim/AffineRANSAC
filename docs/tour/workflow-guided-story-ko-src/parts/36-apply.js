    // ---------- apply S to the meshes ----------
    // Colours by meaning, as in the close-ups: design sky blue, SEM centres mint, errors orange, a hole far
    // off red, contact A gold; images alternate amber and pink so that neighbours differ.
    const cGrey = new T.Color('#C7CCD6');
    const cMint = new T.Color('#7FE0B0');
    const cRed = new T.Color('#FF6B6B');
    const cOrange = new T.Color('#FFB46E');
    const cEdge = new T.Color('#4A5366');
    const cLow = new T.Color('#F2C265');
    const cHigh = new T.Color('#6CC8FF');
    const tmpA = new T.Color();
    const tmpB = new T.Color();
    const setK = (m, k) => { m.userData.k = k; };
    const ST = OBS.map(stOf);
    // a value in [−1, 1] as the jet colour map the app uses
    const jet = (out, v) => {
      const t = clamp((v + 1) / 2, 0, 1);
      return out.setRGB(clamp(1.5 - Math.abs(4 * t - 3), 0, 1), clamp(1.5 - Math.abs(4 * t - 2), 0, 1), clamp(1.5 - Math.abs(4 * t - 1), 0, 1)).convertSRGBToLinear();
    };
    const JET_NM = 0.8;   // the report's maps: the colours run from −0.8 to +0.8 nm
    const DOT_NM = 0.6;   // the calibration plate's dots, where what one window leaves is compared with what three leave
    // the report's fixed parts: the arrows of what is left, the colour map, the grid average
    CON.forEach((c) => {
      putArrow(arr8, c.k, c.X, y8 + 0.01, -c.Y, KR * RES[c.k][0], -KR * RES[c.k][1]);
      colArrow(arr8, c.k, FAR.indexOf(c.k) >= 0 ? cRed : cOrange);
      heat.setColorAt(c.k, jet(tmpA, RES[c.k][0] / JET_NM));
    });
    doneArrows(arr8);
    heat.instanceColor.needsUpdate = true;
    cells.forEach((c, i) => cellMesh.setColorAt(i, jet(tmpA, c.v / (JET_NM * 0.5))));
    cellMesh.instanceColor.needsUpdate = true;
    CON.forEach((c) => colArrow(arr5, c.k, FAR.indexOf(c.k) >= 0 ? cRed : cOrange));
    // pairs that a slip of image 11 makes with the next hole instead
    const SLIPPED = TIES.map((tie) => {
      const a = OBS[tie[0]];
      const b = OBS[tie[1]];
      if (!((a.t === 5 && b.t === 10) || (a.t === 10 && b.t === 5))) return -1;
      const mine = a.t === 5 ? a : b;
      const c = CON[mine.c];
      const n = OBS.find((o) => o.t === 10 && Math.abs(CON[o.c].X - (c.X + PITCH)) < 0.01 && Math.abs(CON[o.c].Y - c.Y) < 0.01);
      return n ? n.k : -1;
    });
    // the centres of the horizontal bands, once
    hlsPts.forEach((p, i) => { const v = patV(p, 0.014); putInst(hlsDots, i, v.x, v.y, v.z, 1); });
    hlsDots.instanceMatrix.needsUpdate = true;

    // A point (u, v) of an image, from its middle, where the image is placed at c and deformed by d: bent by
    // warp (a barrel distortion, the same in every image), stretched and sheared (sx, sy, sh) and turned (rot).
    const NO_DEF = { rot: 0, warp: 0, sx: 0, sy: 0, sh: 0 };
    const warpOf = (warp, u, v) => 1 + warp * 0.07 * (u * u + v * v) / (TS * TS / 4);
    const placeIn = (cx, cy, d, u, v) => {
      const q = warpOf(d.warp, u, v);
      const x = u * q * (1 + d.sx) + d.sh * v * q;
      const y = v * q * (1 + d.sy);
      const c = Math.cos(d.rot);
      const s = Math.sin(d.rot);
      return [cx + c * x - s * y, cy + s * x + c * y];
    };
    // An image's frame and centres on a stitching plate. showOf: how far each image is shown (0: not yet).
    const updSet = (set, lv, centreOf, defOf, pos, slip, showOf) => {
      const y = LVY(lv) + TOP;
      const h = TS / 2;
      TILES.forEach((t) => {
        const c = centreOf(t);
        const d = defOf ? defOf(t) : NO_DEF;
        const show = showOf ? showOf(t) : 1;
        const pts = [];
        for (let e = 0; e < 4; e++) {
          for (let i = 0; i < FSEG; i++) {
            const f = (i / FSEG) * 2 - 1;
            const uv = e === 0 ? [f * h, -h] : e === 1 ? [h, f * h] : e === 2 ? [-f * h, h] : [-h, -f * h];
            const p = placeIn(c[0], c[1], d, uv[0] * show, uv[1] * show);
            pts.push(V(p[0], y + 0.004, -p[1]));
          }
        }
        setPts(set.frames[t.i], pts);
        set.fills[t.i].position.set(c[0], y + 0.001 + t.i * 0.0002, -c[1]);
        set.fills[t.i].rotation.y = d.rot;
        set.fills[t.i].scale.set(Math.max(1e-4, show), 1, Math.max(1e-4, show));
        t.obs.forEach((k) => {
          const o = OBS[k];
          const cc = CON[o.c];
          const p = placeIn(c[0], c[1], d, cc.X - t.X + KS * (o.e[0] - STAGE[t.i][0]), cc.Y - t.Y + KS * (o.e[1] - STAGE[t.i][1]));
          pos[k * 3] = p[0];
          pos[k * 3 + 1] = y + 0.008;
          pos[k * 3 + 2] = -p[1];
          putInst(set.dots, k, p[0], y + 0.008, -p[1], show > 0.5 ? 1 : 0);
          putInst(set.outs, k, p[0], y + 0.006 + (t.i % 2) * 0.0006, -p[1], show > 0.5 ? 1 : 0);
        });
      });
      set.dots.instanceMatrix.needsUpdate = true;
      set.outs.instanceMatrix.needsUpdate = true;
      const a = set.ties.geometry.attributes.position.array;
      TIES.forEach((tie, i) => {
        const p = tie[0] * 3;
        // observations are numbered image by image, so tie[1] is image 11's side of a 6–11 pair
        const q = (slip > 0.5 && SLIPPED[i] >= 0 ? SLIPPED[i] : tie[1]) * 3;
        for (let d = 0; d < 3; d++) {
          a[i * 6 + d] = pos[p + d] + (d === 1 ? 0.002 : 0);
          a[i * 6 + 3 + d] = pos[q + d] + (d === 1 ? 0.002 : 0);
        }
      });
      set.ties.geometry.attributes.position.needsUpdate = true;
    };
    const ringOn = (m, pos) => {
      obsA.forEach((o, j) => putInst(m, j, pos[o.k * 3], pos[o.k * 3 + 1] + 0.004, pos[o.k * 3 + 2], 1));
      m.instanceMatrix.needsUpdate = true;
    };
    // where an image lies on the placing plate: on its way down from the images' plate, image 11 slipped by more
    // than half a pitch (and stitched there, a whole pitch off), the image being tried a pitch aside
    const centreNom = (t) => {
      const s = spreadXY(t);
      return [lerp(s[0], t.X, S.nomT) + (t.i === 10 ? -0.19 * S.slip - 0.11 * S.slipSolve : 0) + (t.i === S.tryI ? S.tryX : 0), lerp(s[1], t.Y, S.nomT)];
    };
    // and on the stitched plate: moved by its solved shift (with image 1 held still: less image 1's shift), all
    // images moved alike, image 6 lined up with one neighbour or shown shifting, the stripes bowed, all images
    // laid on top of each other
    const centreSt = (t) => {
      let x = t.X + KS * (SHIFT[t.i][0] - SHIFT[0][0] * S.gaugeFix) * S.solveT + S.gauge[0];
      let y = t.Y + KS * (SHIFT[t.i][1] - SHIFT[0][1] * S.gaugeFix) * S.solveT + S.gauge[1];
      if (t.i === 5) {
        x += KS * (TUG_E[0] * S.tugE + TUG_S[0] * S.tugS) + S.demoX;
        y += KS * (TUG_E[1] * S.tugE + TUG_S[1] * S.tugS) + S.demoY;
      }
      x += S.bendK * 0.05 * (t.r - 1.5) * (t.r - 1.5);
      return [lerp(x, STACK_X, S.stackT), lerp(y, 0, S.stackT)];
    };
    // how an image is deformed there: a turn, the distortion all images share, and (image 6 as the example, or
    // every image where a per-image affine has added up along the stripes) a stretch and a shear
    const defSt = (t) => {
      const me = t.i === 5 ? 1 : 0;
      const ramp = S.bendK * 0.035 * (t.r - 1.5);
      return {
        rot: S.rotK * ((t.i % 3) - 1) * 0.03 + S.bendK * 0.045 * (1.5 - t.r) + me * S.demoR,
        warp: S.warpK, sx: ramp + me * S.demoA * 0.1, sy: ramp - me * S.demoA * 0.06, sh: me * S.demoA * 0.14
      };
    };
    const showNom = (t) => S.nomShow[t.i];
    // the strip window i of a list of windows corrects: the holes nearer its centre than its neighbours'
    const stripOf = (cs, i) => [i === 0 ? MOS.y0 : (cs[i - 1] + cs[i]) / 2, i === cs.length - 1 ? MOS.y1 : (cs[i] + cs[i + 1]) / 2];

    let first = true;
    let des4A = -1;
    const vis = (k) => first || lvF[k] > 0.001;
    const apply = () => {
      // plates: the two halves of the work tinted in the intro
      plateEdgeMats.forEach((m, k) => m.color.copy(cEdge).lerp(k <= 3 ? cLow : cHigh, S.halves));
      setK(laneMat, S.laneK);
      setK(laneRingMat, S.laneK);
      setK(laneBMat, S.laneK);
      setK(laneBRingMat, S.laneK);

      // 0 the mask
      if (vis(0)) {
        fps.forEach((fp, i) => {
          const p = fpAt(TILES[i], S.recK);
          fp.f.position.copy(at(p[0], p[1], 0, 0.01 + i * 0.0004));
          fp.l.position.copy(at(p[0], p[1], 0, 0.014));
          setK(fpMatA[i], S.fp[i] * (i === S.fpHi ? 2.4 : 1));
          setK(fp.l.material, Math.min(1, S.fp[i] * 1.2));
        });
        setK(recMat, S.recFrameK);
        numMats.forEach((m) => setK(m, S.numK));
        setK(pathMat, S.pathK);
        path.geometry.setDrawRange(0, Math.max(1, Math.floor(S.pathN)));
        setK(bArrow.shaft.material, S.offK);
        setK(bDesignMat, S.offK);
        setK(bDesignFillMat, S.offK);
        const bi = Math.floor(S.beamAt);
        const bf = S.beamAt - bi;
        const ta = TILES[clamp(bi, 0, TILES.length - 1)];
        const tb = TILES[clamp(bi + 1, 0, TILES.length - 1)];
        const bx = lerp(ta.X, tb.X, bf);
        const by = lerp(ta.Y, tb.Y, bf);
        beam.position.set(bx, LVY(0) + TOP + 1.3, -by);
        column.position.set(bx, LVY(0) + TOP + 3.25, -by);
        spot.position.set(bx, LVY(0) + TOP + 0.02, -by);
        setK(beamMat, S.beamK);
        setK(colMat, S.beamK);
        setK(spotMat, S.beamK * (0.7 + 0.3 * Math.sin(g.time * 9)));
      }

      // 1 the images
      if (vis(1)) {
        OV_KEYS.forEach((k) => setK(OVER[k], S.ov[k]));
        setK(cutMat, S.cutK);
        setK(stairMat, S.stairK);
        setK(fineMat, S.fineK);
        setK(stairNBMat, S.stairNBK);
        // contact A: the normals drawn so far, the one being read, the edge points found and the contour
        setK(normMat, S.normK);
        norms.geometry.setDrawRange(0, 2 * Math.floor(clamp(S.normN, 0, NN)));
        setPts(hotNorm, [nrmAt(S.probeI, NR0), nrmAt(S.probeI, NR1)]);
        setK(hotNormMat, S.hotK);
        probe.position.copy(nrmAt(S.probeI, lerp(NR0, NR1, S.probeT)));
        probe.position.y += 0.003;
        setK(probeMat, S.probeK);
        const edge = [];
        for (let i = 0; i < NN; i++) {
          const r = S.edgeR + S.edgeJit * 0.012 * EJ[(i + S.jitSeed * 7) % NN] + (1 - S.edgeJit) * 0.0012 * EJ[(i * 5 + 3) % NN]
            + (i === SPIKE_I ? 0.03 * S.spikeK : 0) + 0.012 * bumpOf(i) * S.bumpK;
          const p = nrmAt(i, r);
          p.y += 0.002;
          edge.push(p);
          putInst(edgeDots, i, p.x, p.y + 0.001, p.z, i < S.edgeN ? 1 : 0);
        }
        edgeDots.instanceMatrix.needsUpdate = true;
        setPts(edgeLine, edge);
        setK(edgeDotMat, S.edgeK);
        setK(edgeLineMat, S.edgeLineK);
        setK(smoothMat, S.smoothK);
        setK(crossMat, S.crossK);
        // the pattern that is not a contact: its picture, its contours, the image above it
        const lit = Math.round(S.contLit);
        setK(patA.mat, S.patK);
        setK(contClosedMat, S.contK * (lit === 2 ? 0.3 : 1));
        setK(contOpenMat, S.contK * (lit === 1 ? 0.3 : 1));
        setK(contTickMat, S.tickK);
        setK(patB.mat, S.patBK);
        setK(contBMat, S.patBK * S.contK);
        const bdx = PAT_OFF[0] * S.patBOff;
        const bdy = lerp(SPR - STEP, 0, S.patBT) + PAT_OFF[1] * S.patBOff + S.patBSlide;
        patBGroup.position.set(bdx, 0, -bdy);
        setPts(patLinks, [].concat(...LINK_AT.map((q) => [patV(q, 0.016), patV([q[0] + bdx, q[1]], 0.016)])));
        setK(linkMat, S.linkK * (Math.abs(bdx) > 0.004 ? 1 : 0));
        setK(hlsOver.mat, S.hlsK);
        setK(hlsCutMat, S.hlsCutK);
        setK(hlsDotMat, S.hlsK * clamp(S.hlsN, 0, 1));
        hlsDots.count = Math.round(hlsPts.length * clamp(S.hlsN / 10, 0, 1));
        OBS.forEach((o) => {
          const t = TILES[o.t];
          const q = onTile(t, CON[o.c].X, CON[o.c].Y);
          const s = S.dots1[o.t];
          putInst(dots1, o.k, q[0], LVY(1) + TOP + 0.011, -q[1], s > 0.01 ? s : 0);
        });
        dots1.instanceMatrix.needsUpdate = true;
      }

      // 2 laid at the recorded places
      if (vis(2)) {
        updSet(NOM, 2, centreNom, null, posN, S.slip, showNom);
        setK(NOM.tieMat, S.tie2);
        setK(NOM.outs.material, S.out2);
        setK(stripMat, S.stripK);
        setK(stripOrdMat, S.stripOrdK);
        setK(ringAMat, S.ringA2);
        ringOn(ringA2, posN);
        setK(path2Mat, S.path2K);
        path2.geometry.setDrawRange(0, Math.max(1, Math.floor(S.path2N)));
      }

      // 3 stitched
      if (vis(3)) {
        updSet(STI, 3, centreSt, defSt, posS, 0, null);
        setK(STI.tieMat, S.tie3);
        setK(STI.outs.material, S.out3);
        setK(ringA3Mat, S.ringA3);
        ringOn(ringA3, posS);
        TILES.forEach((t) => putArrow(shiftArr, t.i, t.X, LVY(3) + TOP + 0.03, -t.Y,
          KA * (SHIFT[t.i][0] - SHIFT[0][0] * S.gaugeFix) * S.shiftK, -KA * (SHIFT[t.i][1] - SHIFT[0][1] * S.gaugeFix) * S.shiftK));
        doneArrows(shiftArr);
        setK(shiftMat, S.shiftK > 0.02 ? 1 : 0);
        setK(fixMat, S.fixK);
        const c6 = centreSt(T5);
        setPts(hi6, rectPts(c6[0] - TS / 2, -c6[1] - TS / 2, c6[0] + TS / 2, -c6[1] + TS / 2, LVY(3) + TOP + 0.012));
        setK(hi6Mat, S.hi6K);
        // what every image is pushed by, over the one frame they share when laid on top of each other
        if (S.warpArrK > 0.01) {
          for (let j = 0; j < WN; j++) {
            for (let i = 0; i < WN; i++) {
              const u = (i / (WN - 1) - 0.5) * TS * 0.88;
              const v = (j / (WN - 1) - 0.5) * TS * 0.88;
              const q = (warpOf(1, u, v) - 1) * 2.4 * S.warpArrK;
              putArrow(warpArr, j * WN + i, STACK_X + u, LVY(3) + TOP + 0.03, -v, u * q, -v * q);
            }
          }
          doneArrows(warpArr);
        }
        setK(warpMat, S.warpArrK > 0.01 ? 1 : 0);
      }

      // 4 the design
      if (vis(4)) {
        const hideA = S.fracK > 0.01 ? 1 : 0;
        if (hideA !== des4A) {
          des4A = hideA;
          putInst(des4, IA, AX, LVY(4) + TOP + 0.004, -AY, hideA ? 0 : 1);
          des4.instanceMatrix.needsUpdate = true;
        }
        fracs.forEach((m, i) => {
          m.position.copy(at(AX, AY + (1 - i) * 0.028 * S.fracT, 4, 0.006));
          setK(m.material, S.fracK);
        });
        setK(centMat, S.centK);
        setK(toneMat, S.toneK);
      }

      // 5 pairs: SEM centres (A's two observations drawn apart until merged), links to the design, arrows
      // SEM − design
      if (vis(5)) {
        const la = link5.geometry.attributes.position.array;
        OBS.forEach((o) => {
          const c = CON[o.c];
          let x = c.X + KP * ST[o.k][0];
          let y = c.Y + KP * ST[o.k][1];
          if (o.c === IA) {
            const j = o === obsA[0] ? -1 : 1;
            x += j * 0.035 * (1 - S.mergeT);
            y -= j * 0.02 * (1 - S.mergeT);
          }
          putInst(sem5, o.k, x, LVY(5) + TOP + 0.008, -y, 1);
          la.set([x, LVY(5) + TOP + 0.007, -y, c.X, LVY(5) + TOP + 0.007, -c.Y], o.k * 6);
        });
        sem5.instanceMatrix.needsUpdate = true;
        link5.geometry.attributes.position.needsUpdate = true;
        setK(link5.material, S.link5);
        if (S.arrow5 > 0.01) {
          CON.forEach((c) => putArrow(arr5, c.k, c.X, LVY(5) + TOP + 0.01, -c.Y, KP * ERR[c.k][0] * S.arrow5, -KP * ERR[c.k][1] * S.arrow5));
          doneArrows(arr5);
        }
        setK(arr5.shaft.material, S.arrow5 > 0.01 ? 1 : 0);
        setK(mark5.mA, S.markA5);
        setK(mark5.mB, S.markB5);
      }

      // 6 calibration
      if (vis(6)) {
        // The window, or one per stripe: where it stands, the strip it corrects, its affine as an outline pushed
        // out of shape (until the window is applied, when the outline comes back onto the window).
        const three = S.sweepMode === 2;
        wins.forEach((w, i) => {
          const M = three ? MW_STR[i] : MW_ALL;
          const p = three ? S.sweepS[i] : S.sweep;
          const n = M.centres.length;
          const wi = clamp(Math.floor(p), 0, n - 1);
          const f = clamp(p - wi, 0, 1);
          const R = WINR[i];
          R.cx = three ? (i - 1) * STEP : 0;
          R.wx = three ? TS - 0.08 : MOS.x1 - MOS.x0 + 0.1;
          R.cy = wi < n - 1 ? lerp(M.centres[wi], M.centres[wi + 1], sstep(0.9, 1, f)) : M.centres[wi];
          const strip = stripOf(M.centres, wi);
          R.m0 = strip[0];
          R.m1 = strip[1];
          const on = S.winK > 0.01 && (three || i === 0);
          w.m.visible = on;
          w.e.visible = on;
          w.mid.visible = on;
          w.midE.visible = on;
          w.film.visible = on;
          if (!on) return;
          const x0 = R.cx - R.wx / 2;
          const x1 = R.cx + R.wx / 2;
          const yb = R.cy - WIN_H / 2;
          const yt = R.cy + WIN_H / 2;
          w.m.scale.set(R.wx, 1, WIN_H);
          w.m.position.copy(at(R.cx, R.cy, 6, 0.003 + i * 0.0005));
          setPts(w.e, rectPts(x0, -yb, x1, -yt, y6 + 0.008));
          w.mid.scale.set(R.wx, 1, R.m1 - R.m0);
          w.mid.position.copy(at(R.cx, (R.m0 + R.m1) / 2, 6, 0.0045 + i * 0.0005));
          setPts(w.midE, rectPts(x0, -R.m0, x1, -R.m1, y6 + 0.0085));
          const amp = K7 * (1 - sstep(0.45, 0.9, f)) * S.filmAmp;
          const fit = M.fits[wi];
          const fp = (X, Y) => { const d = affAt(fit, X, Y); return V(X + amp * d[0], y6 + 0.014, -(Y + amp * d[1])); };
          setPts(w.film, [fp(x0, yb), fp(x1, yb), fp(x1, yb), fp(x1, yt), fp(x1, yt), fp(x0, yt), fp(x0, yt), fp(x0, yb),
            fp(R.cx, yb), fp(R.cx, yt), fp(x0, R.cy), fp(x1, R.cy)]);
        });
        setK(winMat, S.winK);
        setK(winEdgeMat, S.winK);
        setK(midMat, S.midK);
        setK(midEdgeMat, S.midK);
        setK(filmMat, S.filmK);

        // every dot at its design place plus the displacement shown (as far as a window, or RANSAC's model, has
        // been applied to it)
        const gm = S.model || G_FIN;
        const inl = S.iter >= 0 ? ITERS[S.iter].inl : INL;
        const A = DISP[S.dFrom];
        const B = DISP[S.dTo];
        const ta = tail7.geometry.attributes.position.array;
        CON.forEach((c) => {
          let m = S.dMix;
          if (S.sweepMode === 1) m = S.soloWin && WIN_OF[c.k] !== Math.floor(S.sweep) ? 0 : sstep(WIN_OF[c.k] + 0.45, WIN_OF[c.k] + 0.9, S.sweep);
          else if (three) m = sstep(WIN_OF_S[c.k] + 0.45, WIN_OF_S[c.k] + 0.9, S.sweepS[c.s]);
          let dx = A[c.k][0] + (B[c.k][0] - A[c.k][0]) * m;
          let dy = A[c.k][1] + (B[c.k][1] - A[c.k][1]) * m;
          if (S.fitK > 0) {
            const a = affAt(gm, c.X, c.Y);
            dx -= S.fitK * a[0];
            dy -= S.fitK * a[1];
          }
          const x = c.X + K7 * dx;
          const y = c.Y + K7 * dy;
          pos7[c.k * 2] = x;
          pos7[c.k * 2 + 1] = y;
          putInst(pts7, c.k, x, y6 + 0.009, -y, 1);
          tmpA.copy(cMint).lerp(cGrey, S.greyK);
          if (S.heatDot > 0) tmpA.lerp(jet(tmpB, dx / DOT_NM), S.heatDot * m);
          if (S.colorK > 0) tmpA.lerp(inl[c.k] ? cMint : cRed, S.colorK);
          // the holes outside the window stand back
          if (S.hiWin > 0 && Math.abs(c.Y - WINR[0].cy) > WIN_H / 2 + 1e-6) tmpA.lerp(cEdge, 0.85 * S.hiWin);
          pts7.setColorAt(c.k, tmpA);
          ta.set([c.X, y6 + 0.007, -c.Y, x, y6 + 0.007, -y], c.k * 6);
        });
        pts7.instanceMatrix.needsUpdate = true;
        pts7.instanceColor.needsUpdate = true;
        tail7.geometry.attributes.position.needsUpdate = true;
        setK(pts7Mat, S.dotK);
        setK(tailMat, S.tailK);
        setK(tauMat, S.tauK);
        setK(des6Mat, S.desK);
        // the columns through the dots, three of them bold with a straight rule from end to end
        const ca = colLines.geometry.attributes.position.array;
        COLSEG.forEach((sg, i) => {
          ca.set([pos7[sg[0] * 2], y6 + 0.0065, -pos7[sg[0] * 2 + 1], pos7[sg[1] * 2], y6 + 0.0065, -pos7[sg[1] * 2 + 1]], i * 6);
        });
        colLines.geometry.attributes.position.needsUpdate = true;
        setK(colLineMat, S.colK);
        const dotAt = (k, h) => V(pos7[k * 2], y6 + h, -pos7[k * 2 + 1]);
        RULER.forEach((r, s) => {
          setPts(hotCols[s], r[2].map((k) => dotAt(k, 0.011)));
          setPts(rulers[s], [dotAt(r[0], 0.0105), dotAt(r[1], 0.0105)]);
          // while the chord is drawn, the other two bold columns stand back
          setK(hotColMats[s], S.hotColK * (s === CHORD_COL ? 1 : 1 - 0.75 * S.chordK));
        });
        setK(rulerMat, S.rulerK);
        // the straight piece the window's affine makes of one bold column
        {
          const R = WINR[0];
          const M = MW_ALL;
          const X = RULE_X[CHORD_COL];
          const fit = M.fits[clamp(Math.floor(S.sweep), 0, M.centres.length - 1)];
          const cp = (Y) => { const d = affAt(fit, X, Y); return V(X + K7 * d[0], y6 + 0.016, -(Y + K7 * d[1])); };
          setPts(chord, [cp(R.cy - WIN_H / 2), cp(R.cy + WIN_H / 2)]);
          setK(chordMat, S.chordK);
        }
        // the film: a grid bent as the model bends the coordinates, and straight once the model is taken off
        const amp = K7 * S.gridAmp * (1 - S.fitK);
        const ga = grid.geometry.attributes.position.array;
        let n = 0;
        const put = (X, Y) => {
          const d = affAt(gm, X, Y);
          ga[n++] = X + amp * d[0];
          ga[n++] = y6 + 0.005;
          ga[n++] = -(Y + amp * d[1]);
        };
        GX.forEach((X) => { put(X, GY[0]); put(X, GY[GY.length - 1]); });
        GY.forEach((Y) => { put(GX[0], Y); put(GX[GX.length - 1], Y); });
        grid.geometry.attributes.position.needsUpdate = true;
        setK(gridMat, S.gridK);
        // the stripes and the order each was taken in
        stripeBandMats.forEach((m) => setK(m, S.stripeK));
        [0, 1, 2].forEach((s) => {
          const up = s % 2 === 0;
          const len6 = (MOS.y1 - MOS.y0 - 0.5) * clamp(S.timeK - s, 0, 1);
          const y0 = up ? MOS.y0 + 0.25 : MOS.y1 - 0.25;
          putArrow(timeArr, s, (s - 1) * STEP, y6 + 0.02, -y0, 0, up ? -len6 : len6);
        });
        doneArrows(timeArr);
        setK(timeMat, S.timeK > 0.02 ? 0.95 : 0);
        // the other method: the fences, and the one row that shows what a fence is made of
        fenceSets.forEach((F, s) => {
          const f = FENCE[s];
          const ra = F.rib.geometry.attributes.position.array;
          const pts = [];
          f.rows.forEach((r, i) => {
            const line = LINE_X[0] + LINE_X[1] * r[0];
            const v = r[1] - S.subT * (f.curve[i][1] - line);
            const top = at((s - 1) * STEP, r[0], 6, FB + KD * v * S.fenceK);
            const bot = at((s - 1) * STEP, r[0], 6, FB);
            ra.set([bot.x, bot.y, bot.z, top.x, top.y, top.z], i * 6);
            pts.push(top);
          });
          F.rib.geometry.attributes.position.needsUpdate = true;
          F.rib.geometry.computeBoundingSphere();
          setPts(F.curve, pts);
          const k = S.fenceK > 0.01 ? 1 : 0;
          setK(F.rib.material, k);
          setK(F.curve.material, k);
          setK(F.base.material, k);
          setK(F.posts.material, k);
          setK(F.line.material, S.lineK * k);
        });
        const row = FENCE[ROW_S].rows[ROW_I];
        const rx = (ROW_S - 1) * STEP;
        setK(rowBandMat, S.rowK);
        putArrow(rowArr, 0, rx, y6 + 0.022, -ROW_Y, K7 * row[1] * S.rowArrK, -K7 * row[2] * S.rowArrK);
        doneArrows(rowArr);
        setK(rowArrMat, S.rowArrK > 0.02 ? 1 : 0);
        setPts(rowPost, [at(rx, ROW_Y, 6, FB), at(rx, ROW_Y, 6, FB + KD * row[1] * S.rowPostK)]);
        setK(rowPostMat, S.rowPostK > 0.02 ? 1 : 0);
        // RANSAC: the three holes of the sample, joined at their dots
        const tri = S.degK > 0 ? DEGEN : (S.iter >= 0 ? ITERS[S.iter].tri : null);
        if (tri) {
          setPts(triLine, tri.map((k) => dotAt(k, 0.012)));
          tri.forEach((k, j) => putInst(triRings, j, pos7[k * 2], y6 + 0.011, -pos7[k * 2 + 1], 1));
          triRings.instanceMatrix.needsUpdate = true;
        }
        const tk = tri ? Math.max(S.triK, S.degK) : 0;
        triMat.color.set(S.degK > 0 ? '#FF6B6B' : '#FFD36E');
        triRingMat.color.copy(triMat.color);
        setK(triMat, tk);
        setK(triRingMat, tk);
        bRing.position.set(pos7[IB * 2], y6 + 0.013, -pos7[IB * 2 + 1]);
        setK(bRingMat, S.bK);
      }

      // 7 report
      if (vis(7)) {
        setK(heat.material, S.heatK);
        setK(dot8.material, 1 - S.heatK);
        setK(arr8.shaft.material, S.arrow8);
        setK(cellMesh.material, S.cellK);
        walls.forEach((w) => setK(w.material, S.wallK));
        setK(rangeMat, S.rangeK);
        setK(rangeDotMat, S.rangeK);
        setK(mark8.mA, S.mark8);
        setK(mark8.mB, S.mark8);
      }
      first = false;
    };
