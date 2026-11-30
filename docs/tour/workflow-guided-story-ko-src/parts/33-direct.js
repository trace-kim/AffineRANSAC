    // ---------- per-frame animation state, filled by the beat's director ----------
    // resetS gives every plate its finished state (what the step produces), so that the overview shows the
    // whole run; a director then animates the plate its beat is about.
    const S = {
      cap: 99, emph: null, laneK: 0, halves: 0,
      // 0 the mask: footprints (0..1 each), numbers, the order line, the beam (at a tile index, fractional),
      // B's design outline and arrow, the footprints moved to the images' true places, the recorded frames
      fp: new Float32Array(TILES.length), fpHi: -1, numK: 0, pathK: 0, pathN: TILES.length, beamK: 0, beamAt: 0, offK: 0, recK: 0, recFrameK: 0,
      // 1 the images: threshold, denoised, dropped holes, A's outlines (pixel, fine pixel, normals, edge,
      // centre), centres per image, contours
      maskK: 0, cleanK: 0, cutK: 0, stairK: 0, fineK: 0, normK: 0, smoothK: 0, crossK: 0, dots1: new Float32Array(TILES.length), contK: 0,
      // 2 laid at the recorded places: from the images' plate (0) to there (1); overlaps; pair lines; a slip;
      // A's two observations ringed; the holes' outlines
      nomT: 1, stripK: 0, tie2: 0.5, slip: 0, ringA2: 0, out2: 0.6,
      // 3 stitched: how far the solved shifts are applied; a common shift; rotation, distortion; the shifts
      // as arrows
      solveT: 1, tie3: 0, gauge: [0, 0], rotK: 0, warpK: 0, ringA3: 0, out3: 0.6, shiftK: 0,
      // 4 the design: A's pieces (apart 1 → merged 0), the centroid, the tone-reversed file
      fracK: 0, fracT: 0, centK: 0, toneK: 0,
      // 5 pairs: A's two observations merging, links, arrows, A's and B's rings
      mergeT: 1, link5: 0, arrow5: 1, markA5: 0, markB5: 0,
      // 6 drift: the order arrows, the holes, fences risen, the bend subtracted, the common line shown
      timeK: 0, dot6K: 0.35, fenceK: 1, subT: 0, lineK: 0, fenceHi: -1,
      // 7 RANSAC: the sample shown (-1: none), the model drawn and how far it is applied to the dots (0: SEM −
      // design as it is, 1: less the model), the grid, the triangle, inlier colours, B, the circles, windows
      iter: -1, model: null, fitK: 0, gridK: 0.5, gridAmp: 1, triK: 0, colorK: 0, bK: 0, degK: 0, tauK: 0.6, tailK: 1,
      winK: 0, winY: 0, winH: 1.2, winStripe: 0,
      // 8 report: the colour map, the arrows, the side profiles, the grid average, A's and B's rings
      heatK: 1, arrow8: 1, wallK: 0, cellK: 0, mark8: 0
    };
    const DIR_LV = { intro: 99, acquire: 0, detect: 1, overlap: 2, stitch: 3, design: 4, match: 5, drift: 6, ransac: 7, report: 8, recap: 99, idle: 99 };
    // three holes in one row: a sample the area test rejects
    const DEGEN = (() => {
      const row = CON.filter((c) => Math.abs(c.Y - 0.4) < 0.01).map((c) => c.k);
      return [row[2], row[8], row[14]];
    })();
    const pulse = (t, f) => 0.5 + 0.5 * Math.sin(t * (f || 3));

    const resetS = () => {
      S.cap = 99;
      S.emph = null;
      S.laneK = 0;
      S.halves = 0;
      S.fp.fill(0.55);
      S.fpHi = -1;
      S.numK = 0;
      S.pathK = 0;
      S.pathN = TILES.length;
      S.beamK = 0;
      S.beamAt = 0;
      S.offK = 0;
      S.recK = 0;
      S.recFrameK = 0;
      S.maskK = 0;
      S.cleanK = 0;
      S.cutK = 0;
      S.stairK = 0;
      S.fineK = 0;
      S.normK = 0;
      S.smoothK = 0;
      S.crossK = 0;
      S.dots1.fill(1);
      S.contK = 0;
      S.nomT = 1;
      S.stripK = 0;
      S.tie2 = 0.5;
      S.slip = 0;
      S.ringA2 = 0;
      S.out2 = 0.6;
      S.solveT = 1;
      S.tie3 = 0;
      S.gauge[0] = 0;
      S.gauge[1] = 0;
      S.rotK = 0;
      S.warpK = 0;
      S.ringA3 = 0;
      S.out3 = 0.6;
      S.shiftK = 0;
      S.fracK = 0;
      S.fracT = 0;
      S.centK = 0;
      S.toneK = 0;
      S.mergeT = 1;
      S.link5 = 0;
      S.arrow5 = 1;
      S.markA5 = 0;
      S.markB5 = 0;
      S.timeK = 0;
      S.dot6K = 0.35;
      S.fenceK = 1;
      S.subT = 0;
      S.lineK = 0;
      S.fenceHi = -1;
      S.iter = -1;
      S.model = G_FIN;
      S.fitK = 0;
      S.gridK = 0.5;
      S.gridAmp = 1;
      S.triK = 0;
      S.colorK = 0;
      S.bK = 0;
      S.degK = 0;
      S.tauK = 0.6;
      S.tailK = 1;
      S.winK = 0;
      S.winY = 0;
      S.winH = 1.2;
      S.winStripe = 0;
      S.heatK = 1;
      S.arrow8 = 1;
      S.wallK = 0;
      S.cellK = 0;
      S.mark8 = 0;
    };

    // One RANSAC sample as the tour plays it: the triangle, then its model applied to every dot, then the
    // dots coloured by whether they landed inside their circles. t: seconds since the sample came up.
    const showSample = (i, t) => {
      S.iter = i;
      S.model = ITERS[i].g;
      S.triK = 1;
      S.gridAmp = 1;
      S.fitK = sstep(0.8, 2.4, t);
      S.colorK = sstep(2.2, 2.8, t);
    };

    // The beat's director (dir) runs with its phase (ph), the beat clock st and the chapter clock ct.
    const DIRECT = {
      intro(ph, st) {
        if (ph === 'plain') {
          S.cap = 0;
          S.fp.fill(0);
        } else if (ph === 'offset') {
          S.cap = 0;
          S.fp.fill(0);
          S.offK = sstep(0.4, 1.4, st);
        } else if (ph === 'lanes') {
          S.laneK = sstep(0.2, 1.2, st);
        } else if (ph === 'halves') {
          S.halves = sstep(0.2, 1.2, st);
        }
      },
      acquire(ph, st) {
        S.cap = 0;
        if (ph === 'scan') {
          // the beam dwells on an image, then moves to the next one in the order they are taken
          const p = (st * 0.9) % (TILES.length + 1.5);
          const i = Math.min(TILES.length - 1, Math.floor(p));
          const f = p - Math.floor(p);
          S.beamK = p < TILES.length ? 1 : 0;
          S.beamAt = i + (p < TILES.length - 1 ? sstep(0.7, 1, f) : 0);
          for (let j = 0; j < TILES.length; j++) S.fp[j] = p >= TILES.length ? 1 : (j < i ? 1 : (j === i ? sstep(0, 0.6, f) : 0));
          S.fpHi = p < TILES.length ? i : -1;
        } else if (ph === 'order') {
          S.fp.fill(0.8);
          S.numK = sstep(0.2, 0.9, st);
          S.pathK = 1;
          S.pathN = 1 + Math.min(TILES.length - 1, st * 2.2);
        } else if (ph === 'recorded') {
          // the recorded places stay as dashed frames; the footprints move to where the images really were
          S.fp.fill(0.75);
          S.recFrameK = sstep(0.2, 0.8, st);
          S.recK = sstep(1.2, 2.8, st);
        } else if (ph === 'one') {
          S.fp.fill(0.25);
          S.fp[5] = 1;
          S.fpHi = 5;
        } else {
          S.fp.fill(0.9);
          S.numK = 1;
        }
      },
      detect(ph, st) {
        S.cap = 1;
        S.dots1.fill(0);
        if (ph === 'mask') S.maskK = sstep(0.5, 1.6, st);
        else if (ph === 'drop') {
          S.maskK = 1;
          S.cutK = sstep(0.3, 0.9, st) * (0.65 + 0.35 * pulse(st, 4));
        } else if (ph === 'stair') {
          S.stairK = sstep(0.3, 1.0, st);
        } else if (ph === 'edge') {
          S.stairK = 1 - 0.6 * sstep(3.0, 3.8, st);
          S.normK = sstep(0.6, 1.4, st);
          S.smoothK = sstep(2.6, 3.4, st);
        } else if (ph === 'normals') {
          S.stairK = 1;
          S.normK = sstep(0.4, 1.2, st);
        } else if (ph === 'centre') {
          S.smoothK = 1;
          S.crossK = sstep(0.3, 0.9, st);
        } else if (ph === 'centres') {
          for (let i = 0; i < TILES.length; i++) S.dots1[i] = sstep(0.2 + i * 0.12, 0.5 + i * 0.12, st);
        } else if (ph === 'denoise') {
          S.cleanK = sstep(0.8, 1.8, st);
        } else if (ph === 'upscale') {
          S.stairK = 1 - sstep(1.0, 1.8, st);
          S.fineK = sstep(1.0, 1.8, st);
          S.smoothK = sstep(2.6, 3.2, st) * 0.8;
        } else if (ph === 'contours') {
          S.contK = sstep(0.3, 1.2, st);
        }
      },
      overlap(ph, st) {
        S.cap = 2;
        S.tie2 = 0;
        if (ph === 'drop') {
          S.nomT = sstep(0.6, 2.4, st);
          S.out2 = 0.6 * sstep(2.2, 2.8, st);
        } else if (ph === 'strips') S.stripK = sstep(0.2, 0.8, st) * (0.6 + 0.4 * pulse(st, 2.5));
        else if (ph === 'gap') {
          S.stripK = 0.3;
          S.out2 = 1;
          S.ringA2 = sstep(0.3, 0.9, st);
        } else if (ph === 'gapAll') {
          S.stripK = 0.3;
          S.out2 = 1;
          S.ringA2 = 0.5;
        } else if (ph === 'ties') {
          S.tie2 = sstep(0.4, 1.6, st);
        } else if (ph === 'slip') {
          S.out2 = 1;
          S.tie2 = 1;
          S.slip = sstep(0.6, 2.0, st);
        }
      },
      stitch(ph, st) {
        S.cap = 3;
        if (ph === 'before') {
          S.solveT = 0;
          S.tie3 = sstep(0.2, 0.8, st);
        } else if (ph === 'solve') {
          S.solveT = sstep(1.0, 3.2, st);
          S.tie3 = 1 - 0.7 * S.solveT;
          S.shiftK = sstep(1.0, 3.2, st);
        } else if (ph === 'gauge') {
          // every image moved alike: the overlaps do not notice, so the mean shift is fixed at zero
          const k = 1 - sstep(5.0, 6.0, st);
          S.gauge[0] = 0.32 * Math.sin(st * 1.7) * k * sstep(0.3, 1.0, st);
          S.gauge[1] = 0.2 * Math.sin(st * 1.1 + 0.6) * k * sstep(0.3, 1.0, st);
        } else if (ph === 'joined') {
          S.out3 = 1;
          S.ringA3 = sstep(0.3, 0.9, st);
        } else if (ph === 'models') {
          S.rotK = Math.sin(st * 1.3) * sstep(0.3, 1.0, st);
        } else if (ph === 'warpTiles') {
          S.warpK = sstep(0.4, 1.4, st) * (0.75 + 0.25 * Math.sin(st * 1.6));
        }
      },
      design(ph, st) {
        S.cap = 4;
        if (ph === 'fracture') {
          // A's pieces as the file stores them, then merged, then the centroid of the merged shape
          S.fracK = 1;
          S.fracT = 1 - sstep(1.8, 3.0, st);
          S.centK = sstep(3.2, 3.8, st);
        } else if (ph === 'tone') {
          S.toneK = sstep(0.3, 0.9, st) * (0.55 + 0.45 * pulse(st, 1.6));
        }
      },
      match(ph, st) {
        S.cap = 5;
        if (ph === 'pair') {
          S.arrow5 = 0;
          S.link5 = sstep(0.3, 1.2, st);
          S.mergeT = 0;
        } else if (ph === 'merge') {
          S.arrow5 = 0;
          S.link5 = 0.6;
          S.mergeT = sstep(0.8, 2.4, st);
          S.markA5 = 1;
        } else if (ph === 'arrows') {
          S.arrow5 = sstep(0.2, 1.4, st);
          S.markA5 = sstep(1.2, 1.8, st);
          S.markB5 = S.markA5;
        } else {
          S.markA5 = 0.5;
          S.markB5 = 0.5;
        }
      },
      drift(ph, st) {
        S.cap = 6;
        if (ph === 'time') {
          S.fenceK = 0;
          S.dot6K = 0.8;
          // the arrows are drawn again and again, as the stripes are taken one after the other
          const p = (st * 0.55) % 4.2;
          S.timeK = Math.min(3, p);
        } else if (ph === 'rows') {
          S.dot6K = 0.6;
          S.fenceK = sstep(0.4, 2.0, st);
        } else if (ph === 'bend') {
          S.lineK = sstep(1.0, 1.8, st);
        } else if (ph === 'subtract') {
          S.lineK = 1;
          S.subT = sstep(1.6, 3.6, st);
        } else if (ph === 'done') {
          S.lineK = 1;
          S.subT = 1;
        }
      },
      ransac(ph, st) {
        S.cap = 7;
        S.gridK = 1;
        if (ph === 'raw') {
          // the pattern in SEM − design, and the grid bent the same way
          S.gridAmp = sstep(0.6, 1.8, st);
        } else if (ph === 'film') {
          // the film straightened: the model taken off every dot
          S.fitK = sstep(1.2, 3.6, st);
        } else if (ph === 'far') {
          S.bK = sstep(0.3, 0.9, st) * (0.6 + 0.4 * pulse(st, 4));
        } else if (ph === 'sample') {
          S.iter = 0;
          S.model = ITERS[0].g;
          S.triK = sstep(0.3, 0.9, st);
          S.gridAmp = sstep(1.2, 2.2, st);
        } else if (ph === 'apply') {
          showSample(0, st);
        } else if (ph === 'applyB') {
          showSample(IT_B, st);
          S.bK = 1;
        } else if (ph === 'iterate') {
          // the samples one after the other; the last one is the best and stays
          const per = 3.4;
          const i = Math.min(ITERS.length - 1, Math.floor(st / per));
          showSample(i, st - i * per);
        } else if (ph === 'refit') {
          S.fitK = 1;
          S.colorK = 1;
          S.bK = sstep(0.4, 1.0, st);
        } else if (ph === 'degenerate') {
          S.iter = 0;
          S.degK = sstep(0.3, 0.9, st);
          S.gridK = 0.25;
        } else if (ph === 'window' || ph === 'windowStripe') {
          S.gridK = 0.15;
          S.tailK = 0.7;
          S.winK = sstep(0.2, 0.8, st);
          S.winStripe = ph === 'windowStripe' ? 1 : 0;
          const span = MOS.y1 - MOS.y0 - S.winH;
          S.winY = MOS.y0 + S.winH / 2 + span * (0.5 - 0.5 * Math.cos(st * 0.45));
        }
      },
      report(ph, st) {
        S.cap = 8;
        if (ph === 'arrows') {
          S.heatK = 0;
          S.arrow8 = sstep(0.2, 1.2, st);
        } else if (ph === 'truth') {
          S.heatK = 0;
          S.mark8 = sstep(0.2, 0.8, st);
        } else if (ph === 'heat') {
          S.heatK = sstep(0.2, 1.0, st);
          S.arrow8 = 0.25;
        } else if (ph === 'profiles') {
          S.arrow8 = 0;
          S.wallK = sstep(0.3, 1.2, st);
        } else if (ph === 'grid') {
          S.arrow8 = 0;
          S.heatK = 1 - sstep(0.5, 1.4, st);
          S.cellK = sstep(0.5, 1.4, st);
        }
      },
      recap(ph, st) {
        if (ph === 'lanes') S.laneK = sstep(0.2, 1.2, st);
      },
      idle() { }
    };
    const direct = () => {
      resetS();
      const run = g.sel && DIRECT[g.dir] ? g.dir : null;
      if (run) {
        S.cap = DIR_LV[run] != null ? DIR_LV[run] : 99;
        DIRECT[run](g.ph, g.st, g.ct);
      } else DIRECT.idle(g.time);
    };

    // moving anchors: contact A's two observations on the placing and stitching plates
    const posN = new Float32Array(OBS.length * 3);
    const posS = new Float32Array(OBS.length * 3);
    const midOf = (pos, lv) => {
      const a = obsA[0].k * 3;
      const b = obsA[1].k * 3;
      return V(Math.max(pos[a], pos[b]) + CR + 0.02, LVY(lv) + TOP + 0.01, (pos[a + 2] + pos[b + 2]) / 2);
    };
    ancFn('pairA2', () => midOf(posN, 2));
    ancFn('pairA3', () => midOf(posS, 3));
