    // ---------- apply S to the meshes ----------
    // Colours by meaning, as in the close-ups: design sky blue, SEM centres mint, errors orange, an outlier
    // red, contact A gold; images alternate amber and pink so that neighbours differ.
    const cGrey = new T.Color('#8B93A3');
    const cMint = new T.Color('#7FE0B0');
    const cRed = new T.Color('#FF6B6B');
    const cOrange = new T.Color('#FFB46E');
    const cEdge = new T.Color('#4A5366');
    const cLow = new T.Color('#F2C265');
    const cHigh = new T.Color('#6CC8FF');
    const tmpA = new T.Color();
    const setK = (m, k) => { m.userData.k = k; };
    const ST = OBS.map(stOf);
    // a value in [−1, 1] as the jet colour map the app uses
    const jet = (out, v) => {
      const t = clamp((v + 1) / 2, 0, 1);
      return out.setRGB(clamp(1.5 - Math.abs(4 * t - 3), 0, 1), clamp(1.5 - Math.abs(4 * t - 2), 0, 1), clamp(1.5 - Math.abs(4 * t - 1), 0, 1)).convertSRGBToLinear();
    };
    const JET_NM = 0.6;
    // the report's fixed parts: residual arrows, the colour map, the grid average
    CON.forEach((c) => {
      putArrow(arr8, c.k, c.X, LVY(8) + TOP + 0.01, -c.Y, KR * RES[c.k][0], -KR * RES[c.k][1]);
      colArrow(arr8, c.k, INL[c.k] ? cOrange : cRed);
      heat.setColorAt(c.k, jet(tmpA, RES[c.k][0] / JET_NM));
    });
    doneArrows(arr8);
    heat.instanceColor.needsUpdate = true;
    cells.forEach((c, i) => cellMesh.setColorAt(i, jet(tmpA, c.v / (JET_NM * 0.5))));
    cellMesh.instanceColor.needsUpdate = true;
    CON.forEach((c) => colArrow(arr5, c.k, c.k === IB ? cRed : cOrange));
    // ties that a slip of image 11 pairs with the next hole instead
    const SLIPPED = TIES.map((tie) => {
      const a = OBS[tie[0]];
      const b = OBS[tie[1]];
      if (!((a.t === 5 && b.t === 10) || (a.t === 10 && b.t === 5))) return -1;
      const mine = a.t === 5 ? a : b;
      const c = CON[mine.c];
      const n = OBS.find((o) => o.t === 10 && Math.abs(CON[o.c].X - (c.X + PITCH)) < 0.01 && Math.abs(CON[o.c].Y - c.Y) < 0.01);
      return n ? n.k : -1;
    });

    // An image's frame and centres on a stitching plate: placed at c, turned by rot, and bent by warp
    // (a barrel distortion, the same in every image).
    const placeIn = (cx, cy, rot, warp, u, v) => {
      const q = 1 + warp * 0.07 * (u * u + v * v) / (TS * TS / 4);
      const x = u * q;
      const y = v * q;
      const c = Math.cos(rot);
      const s = Math.sin(rot);
      return [cx + c * x - s * y, cy + s * x + c * y];
    };
    const updSet = (set, lv, centreOf, rot, warp, pos, slip) => {
      const y = LVY(lv) + TOP;
      const h = TS / 2;
      TILES.forEach((t) => {
        const c = centreOf(t);
        const r = rot * ((t.i % 3) - 1) * 0.03;
        const pts = [];
        for (let e = 0; e < 4; e++) {
          for (let i = 0; i < FSEG; i++) {
            const f = (i / FSEG) * 2 - 1;
            const uv = e === 0 ? [f * h, -h] : e === 1 ? [h, f * h] : e === 2 ? [-f * h, h] : [-h, -f * h];
            const p = placeIn(c[0], c[1], r, warp, uv[0], uv[1]);
            pts.push(V(p[0], y + 0.004, -p[1]));
          }
        }
        setPts(set.frames[t.i], pts);
        set.fills[t.i].position.set(c[0], y + 0.001 + t.i * 0.0002, -c[1]);
        set.fills[t.i].rotation.y = r;
        t.obs.forEach((k) => {
          const o = OBS[k];
          const cc = CON[o.c];
          const p = placeIn(c[0], c[1], r, warp, cc.X - t.X + KS * (o.e[0] - STAGE[t.i][0]), cc.Y - t.Y + KS * (o.e[1] - STAGE[t.i][1]));
          pos[k * 3] = p[0];
          pos[k * 3 + 1] = y + 0.008;
          pos[k * 3 + 2] = -p[1];
          putInst(set.dots, k, p[0], y + 0.008, -p[1], 1);
        });
      });
      set.dots.instanceMatrix.needsUpdate = true;
      const a = set.ties.geometry.attributes.position.array;
      TIES.forEach((tie, i) => {
        const p = tie[0] * 3;
        // observations are numbered image by image, so tie[1] is image 11's side of a 6–11 tie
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

    let first = true;
    let des4A = -1;
    const vis = (k) => first || lvF[k] > 0.001;
    const apply = () => {
      // plates: the halves of the work tinted in the intro
      plateEdgeMats.forEach((m, k) => m.color.copy(cEdge).lerp(k <= 3 ? cLow : cHigh, S.halves));
      setK(laneMat, S.laneK);
      setK(laneRingMat, S.laneK);

      // 0 the mask
      if (vis(0)) {
        fpMatA.forEach((m, i) => setK(m, S.fp[i] * (i === S.fpHi ? 2.4 : 1)));
        fpLine.forEach((l, i) => setK(l.material, Math.min(1, S.fp[i] * 1.2)));
        numMats.forEach((m) => setK(m, S.numK));
        setK(pathMat, S.pathK);
        path.geometry.setDrawRange(0, Math.max(1, Math.floor(S.pathN)));
        setK(aArrow.shaft.material, S.offK);
        setK(aDesign.material, 0.35 + 0.65 * S.offK);
        setK(aDesignFill.material, S.offK);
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
        setK(maskOverMat, S.maskK);
        setK(cleanOverMat, S.cleanK);
        setK(cutMat, S.cutK);
        setK(stairMat, S.stairK);
        setK(fineMat, S.fineK);
        setK(normMat, S.normK);
        setK(smoothMat, S.smoothK);
        setK(crossMat, S.crossK);
        setK(axMat, S.axesK);
        setK(contMat, S.contK);
        OBS.forEach((o) => {
          const t = TILES[o.t];
          const q = onTile(t, CON[o.c].X, CON[o.c].Y);
          const s = S.dots1[o.t];
          putInst(dots1, o.k, q[0], LVY(1) + TOP + 0.011, -q[1], s > 0.01 ? s : 0);
        });
        dots1.instanceMatrix.needsUpdate = true;
      }

      // 2 laid at the recorded places (image 11 slips by more than half a pitch in the trap)
      if (vis(2)) {
        updSet(NOM, 2, (t) => {
          const s = spreadXY(t);
          return [lerp(s[0], t.X, S.nomT) + (t.i === 10 ? -0.19 * S.slip : 0), lerp(s[1], t.Y, S.nomT)];
        }, 0, 0, posN, S.slip);
        setK(NOM.tieMat, S.tie2);
        setK(stripMat, S.stripK);
        setK(ringAMat, S.ringA2);
        ringOn(ringA2, posN);
      }

      // 3 stitched
      if (vis(3)) {
        updSet(STI, 3, (t) => [t.X + KS * SHIFT[t.i][0] * S.solveT + S.gauge[0], t.Y + KS * SHIFT[t.i][1] * S.solveT + S.gauge[1]], S.rotK, S.warpK, posS, 0);
        setK(STI.tieMat, S.tie3);
        setK(ringA3Mat, S.ringA3);
        ringOn(ringA3, posS);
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

      // 5 pairs: SEM centres (image 9 at first off by the shift the vote finds; A's two observations apart
      // until merged), links to the design, arrows SEM − design
      if (vis(5)) {
        const la = link5.geometry.attributes.position.array;
        OBS.forEach((o) => {
          const c = CON[o.c];
          let x = c.X + KP * ST[o.k][0];
          let y = c.Y + KP * ST[o.k][1];
          if (o.t === 8) { x += 0.24 * (1 - S.voteT); y -= 0.17 * (1 - S.voteT); }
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
      }

      // 6 drift fences
      if (vis(6)) {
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
          const k = S.fenceHi < 0 || S.fenceHi === s ? 1 : 0.3;
          setK(F.rib.material, k);
          setK(F.curve.material, k);
          setK(F.line.material, S.lineK * k);
        });
      }

      // 7 RANSAC
      if (vis(7)) {
        const inl = S.iter >= 0 ? ITERS[S.iter].inl : INL;
        CON.forEach((c) => pts7.setColorAt(c.k, tmpA.copy(cGrey).lerp(inl[c.k] ? cMint : cRed, S.colorK)));
        pts7.instanceColor.needsUpdate = true;
        const gm = S.gridG || G_FIN;
        const amp = KG * S.gridAmp;
        const ga = grid.geometry.attributes.position.array;
        let n = 0;
        const put = (X, Y) => {
          const d = affAt(gm, X, Y);
          ga[n++] = X + amp * d[0];
          ga[n++] = LVY(7) + TOP + 0.006;
          ga[n++] = -(Y + amp * d[1]);
        };
        GX.forEach((X) => { put(X, GY[0]); put(X, GY[GY.length - 1]); });
        GY.forEach((Y) => { put(GX[0], Y); put(GX[GX.length - 1], Y); });
        grid.geometry.attributes.position.needsUpdate = true;
        setK(gridMat, S.gridK);
        const tri = S.degK > 0 ? DEGEN : (S.iter >= 0 ? ITERS[S.iter].tri : null);
        if (tri) {
          setPts(triLine, tri.map((k) => at(CON[k].X, CON[k].Y, 7, 0.012)));
          tri.forEach((k, j) => putInst(triRings, j, CON[k].X, LVY(7) + TOP + 0.01, -CON[k].Y, 1));
          triRings.instanceMatrix.needsUpdate = true;
        }
        const tk = tri ? Math.max(S.triK, S.degK) : 0;
        triMat.color.set(S.degK > 0 ? '#FF6B6B' : '#FFD36E');
        triRingMat.color.copy(triMat.color);
        setK(triMat, tk);
        setK(triRingMat, tk);
        setK(bRingMat, S.bK);
        wins.forEach((w, i) => {
          const on = S.winStripe ? 1 : (i === 0 ? 1 : 0);
          const wx = S.winStripe ? STEP - 0.12 : MOS.x1 - MOS.x0;
          const cx = S.winStripe ? (i - 1) * STEP : 0;
          const cy = clamp(S.winY + (S.winStripe ? [0, 0.9, -0.7][i] : 0), MOS.y0 + S.winH / 2, MOS.y1 - S.winH / 2);
          w.m.scale.set(wx, 1, S.winH);
          w.m.position.copy(at(cx, cy, 7, 0.004 + i * 0.0005));
          w.m.visible = on > 0;
          w.e.visible = on > 0;
          setPts(w.e, rectPts(cx - wx / 2, -cy - S.winH / 2, cx + wx / 2, -cy + S.winH / 2, LVY(7) + TOP + 0.008));
        });
        setK(winMat, S.winK);
        setK(winEdgeMat, S.winK);
      }

      // 8 report
      if (vis(8)) {
        setK(heat.material, S.heatK);
        setK(dot8.material, 1 - S.heatK);
        setK(arr8.shaft.material, S.arrow8);
        setK(cellMesh.material, S.cellK);
        walls.forEach((w) => setK(w.material, S.wallK));
      }
      first = false;
    };
