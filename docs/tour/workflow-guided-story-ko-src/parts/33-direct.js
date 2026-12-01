    // ---------- per-frame animation state, filled by the beat's director ----------
    // resetS gives every plate its finished state (what the step produces), so that the overview shows the
    // whole run; a director then animates the plate its beat is about. DEF holds the finished state of every
    // plain value; the arrays and S.ov are reset beside it.
    const OV_KEYS = Object.keys(OVER);
    const DEF = {
      cap: 99, emph: null, laneK: 0, halves: 0,
      // 0 the mask: the footprint lit (-1: none), numbers, the order line, the beam (at a tile index,
      // fractional), B's design outline and arrow, the footprints moved to the images' true places, the
      // recorded frames
      fpHi: -1, numK: 0, pathK: 0, pathN: TILES.length, beamK: 0, beamAt: 0, offK: 0, recK: 0, recFrameK: 0,
      // 1 the images: dropped holes; contact A's outlines (pixel, fine pixel, without a band), the normals (how
      // many are drawn, the one read and how far along it), the edge points (how many, their radius, their
      // scatter and which scatter, a point alone out of line, a bump), the contour and the centre
      cutK: 0, stairK: 0, fineK: 0, stairNBK: 0, normK: 0, normN: NN, hotK: 0, probeK: 0, probeI: 0, probeT: 0,
      edgeN: 0, edgeK: 0, edgeR: RE, edgeJit: 0, jitSeed: 0, spikeK: 0, bumpK: 0, edgeLineK: 0, smoothK: 0, crossK: 0,
      // a pattern that is not a contact: A's picture, its contours (closed and open ones lit in turn), the side
      // they face; B's picture, how far it has slid in, how far off it still lies, a slide along the lines, the
      // links between the two images' edges; the horizontal lines, their cuts and the slices measured
      patK: 0, contK: 0, contLit: 0, tickK: 0, patBK: 0, patBT: 1, patBOff: 0, patBSlide: 0, linkK: 0,
      hlsK: 0, hlsCutK: 0, hlsN: 0,
      // 2 laid at the recorded places: from the images' plate (0) to there (1); overlaps (all, and those of
      // images taken one after the other); pair lines; a slip of image 11 and where the stitching then puts it;
      // A's two observations ringed; the holes' outlines; the order line; the image being tried at a shift
      nomT: 1, stripK: 0, stripOrdK: 0, tie2: 0.5, slip: 0, slipSolve: 0, ringA2: 0, out2: 0.6, path2K: 0, path2N: TILES.length,
      tryI: -1, tryX: 0,
      // 3 stitched: how far the solved shifts are applied; image 6 lined up with one neighbour alone (east,
      // south); rotation, an image shown shifting, turning and shearing, a bow along the stripes, distortion;
      // the shifts as arrows, with one image held still; the images laid on top of each other
      solveT: 1, tie3: 0, tugE: 0, tugS: 0, hi6K: 0, rotK: 0, demoX: 0, demoY: 0, demoR: 0, demoA: 0, bendK: 0, warpK: 0,
      ringA3: 0, out3: 0.6, shiftK: 0, gaugeFix: 0, fixK: 0, stackT: 0, warpArrK: 0,
      // 4 the design: A's pieces (apart 1 → merged 0), the centroid, the tone-reversed file
      fracK: 0, fracT: 0, centK: 0, toneK: 0,
      // 5 pairs: A's two observations merging, links, arrows, A's and B's rings
      mergeT: 1, link5: 0, arrow5: 1, markA5: 0, markB5: 0,
      // 6 calibration. The dots: which displacements they show (from → to, by dMix, or band by band as a
      // window sweeps: sweepMode 1 across all stripes, 2 per stripe), their colour (greyK: not yet judged),
      // the holes of the window lit (hiWin); tails, design marks, column lines, three bold columns and rules.
      // (heatDot: a dot a method has been applied to is coloured by the x of what is left of it, as the result's map)
      dFrom: 'raw', dTo: 'mwPer', dMix: 1, sweepMode: 0, sweep: 0, soloWin: false, dotK: 1, greyK: 0, hiWin: 0, heatDot: 0, tailK: 1, desK: 0.8,
      colK: 0, hotColK: 0, rulerK: 0, stripeK: 0, timeK: 0,
      // the window: shown, its band, the strip it corrects, its fitted affine (how far out of shape, with a
      // wobble while it is being fitted), the straight piece it makes of a column
      winK: 0, midK: 0, filmK: 0, filmAmp: 1, chordK: 0,
      // the other method: the fences (risen, the bend subtracted, the common line), one row (its band, its
      // mean as an arrow, its post); RANSAC (the sample shown, -1: none; its model and how far it is applied;
      // the film grid; the triangle; inlier colours; B; a rejected sample; the 0.5 nm circles)
      fenceK: 0, subT: 0, lineK: 0, rowK: 0, rowArrK: 0, rowPostK: 0,
      iter: -1, model: null, fitK: 0, gridK: 0, gridAmp: 1, triK: 0, colorK: 0, bK: 0, degK: 0, tauK: 0,
      // 7 report: the colour map, the arrows, the side profiles, the grid average, A's and B's rings
      // (rangeK: the row means' largest and smallest value marked on their graph)
      heatK: 1, arrow8: 1, wallK: 0, rangeK: 0, cellK: 0, mark8: 0
    };
    const S = Object.assign({}, DEF, {
      fp: new Float32Array(TILES.length), dots1: new Float32Array(TILES.length), nomShow: new Float32Array(TILES.length),
      gauge: [0, 0], sweepS: [0, 0, 0], ov: {}
    });
    const DIR_LV = { intro: 99, acquire: 0, detect: 1, overlap: 2, stitch: 3, design: 4, match: 5, calib: 6, report: 7, recap: 99, idle: 99 };
    // three holes in one row: a sample the area test rejects
    const DEGEN = (() => {
      const row = CON.filter((c) => Math.abs(c.Y - 0.4) < 0.01).map((c) => c.k);
      return [row[2], row[10], row[18]];
    })();
    const pulse = (t, f) => 0.5 + 0.5 * Math.sin(t * (f || 3));

    const resetS = () => {
      Object.assign(S, DEF);
      S.fp.fill(0.55);
      S.dots1.fill(1);
      S.nomShow.fill(1);
      S.gauge[0] = 0;
      S.gauge[1] = 0;
      S.sweepS[0] = 0;
      S.sweepS[1] = 0;
      S.sweepS[2] = 0;
      OV_KEYS.forEach((k) => { S.ov[k] = 0; });
      S.model = G_FIN;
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
    // The other method's plate: the holes as stitched along the measurement order (drift), or after the drift
    // step with RANSAC's circles (ransac).
    const driftPlate = () => {
      S.dFrom = 'ord';
      S.dTo = 'err2';
      S.dMix = 0;
      S.stripeK = 1;
      S.tailK = 0.5;
    };
    const ransacPlate = () => {
      S.dFrom = 'err2';
      S.dTo = 'err2';
      S.greyK = 1;
      S.gridK = 1;
      S.tauK = 0.6;
      S.desK = 0;
    };
    // Seconds one window takes while the tour sweeps the windows over the plate, and the sweep itself.
    const WIN_SEC = 0.85;
    const N_WIN = MW_ALL.centres.length;
    const sweepAll = (t) => {
      S.dFrom = 'raw';
      S.dTo = 'mwAll';
      S.sweepMode = 1;
      S.sweep = clamp(t / WIN_SEC, 0, N_WIN);
      S.winK = 1 - sstep(N_WIN - 0.1, N_WIN, S.sweep);
      S.midK = S.winK;
      S.filmK = S.winK;
    };
    const sweepStripes = (t) => {
      S.dFrom = 'raw';
      S.dTo = 'mwPer';
      S.sweepMode = 2;
      // the three stripes start a little apart, so that the windows are seen to run on their own
      [0, 0.9, 0.45].forEach((d, s) => { S.sweepS[s] = clamp((t - d) / WIN_SEC, 0, N_WIN); });
      S.winK = 1 - sstep(N_WIN - 0.1, N_WIN, Math.min(S.sweepS[0], S.sweepS[1], S.sweepS[2]));
      S.midK = S.winK;
      S.filmK = S.winK;
    };
    // One window held where the tour looks at it (the fifth, in the middle of the plate): p is how far its own
    // step has run (0 arrived, 0.45 fitted, 0.9 applied). solo: the windows before it are left out, so that every
    // hole inside it still shows the difference the window is fitted to.
    const WIN_AT = 4;
    const holdWindow = (p, solo) => {
      S.dFrom = 'raw';
      S.dTo = 'mwAll';
      S.sweepMode = 1;
      S.sweep = WIN_AT + p;
      S.soloWin = !!solo;
      S.winK = 1;
    };

    // The beat's director (dir) runs with its phase (ph), the beat clock st (which starts again when a beat
    // with a motion to watch has played and rested: LOOPS) and the chapter clock ct.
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
        if (ph === 'band') {
          // the bright band first, then the regions it encloses
          S.ov.band = sstep(0.5, 1.5, st);
          S.ov.region = sstep(2.2, 3.2, st);
        } else if (ph === 'drop') {
          S.ov.band = 1;
          S.ov.region = 1;
          S.cutK = sstep(0.3, 0.9, st) * (0.65 + 0.35 * pulse(st, 4));
        } else if (ph === 'stair') {
          S.stairK = sstep(0.3, 1.0, st);
        } else if (ph === 'edge') {
          // the normals one after the other, the brightness read along one of them, then the edge found on each
          S.stairK = 1 - 0.55 * sstep(4.6, 5.4, st);
          S.normK = 0.8;
          S.normN = NN * sstep(0.4, 1.8, st);
          S.hotK = sstep(1.9, 2.3, st);
          S.probeK = S.hotK * (1 - sstep(4.3, 4.6, st));
          S.probeT = sstep(2.3, 4.2, st);
          S.edgeK = 1;
          S.edgeN = NN * sstep(4.5, 6.0, st);
          S.edgeLineK = sstep(6.0, 6.6, st);
        } else if (ph === 'centre') {
          S.smoothK = 1;
          S.crossK = sstep(0.3, 0.9, st);
        } else if (ph === 'centres') {
          for (let i = 0; i < TILES.length; i++) S.dots1[i] = sstep(0.2 + i * 0.12, 0.5 + i * 0.12, st);
        } else if (ph === 'otsu') {
          // an image without a bright band: the dark pixels are taken instead
          S.ov.noband = sstep(0.3, 1.0, st);
          S.ov.nbMask = sstep(1.8, 2.8, st);
        } else if (ph === 'flatten') {
          // the background brightens to the right: one threshold takes background on the left and misses holes
          // on the right; with the background taken off it takes every hole
          const flat = sstep(4.0, 5.0, st);
          S.ov.noband = 1;
          S.ov.ramp = sstep(0.3, 0.9, st) * (1 - flat);
          S.ov.rampMask = sstep(1.6, 2.4, st) * (1 - flat);
          S.ov.nbMask = flat;
        } else if (ph === 'denoise') {
          const den = sstep(4.0, 5.0, st);
          S.ov.noisy = sstep(0.3, 0.9, st);
          S.ov.noisyBand = sstep(1.6, 2.4, st) * (1 - den);
          S.ov.clean = den;
          S.ov.band = den * sstep(4.6, 5.2, st);
        } else if (ph === 'upscale') {
          S.stairK = 1 - sstep(1.4, 2.2, st);
          S.fineK = sstep(1.4, 2.2, st);
        } else if (ph === 'normals') {
          S.stairK = 1;
          S.normK = 0.8;
          S.normN = NN * sstep(0.4, 2.6, st);
          S.hotK = sstep(2.8, 3.2, st);
          S.probeK = S.hotK;
          S.probeT = 0.5 - 0.5 * Math.cos(Math.max(0, st - 3.2) * 2.2);
        } else if (ph === 'mid') {
          S.stairK = 0.45;
          S.normK = 0.5;
          S.edgeK = 1;
          S.edgeN = NN * sstep(0.5, 3.0, st);
          S.edgeLineK = sstep(3.0, 3.8, st);
        } else if (ph === 'thresh') {
          S.ov.noband = 1;
          S.stairNBK = 0.6;
          S.normK = 0.5;
          S.edgeK = 1;
          S.edgeR = CR;
          S.edgeN = NN * sstep(0.5, 3.0, st);
          S.edgeLineK = sstep(3.0, 3.8, st);
        } else if (ph === 'grad') {
          // every point decided alone on a noisy slope: the points scatter, and scatter anew with other noise
          S.normK = 0.5;
          S.edgeK = 1;
          S.edgeN = NN;
          S.edgeJit = 1;
          S.jitSeed = Math.floor(st / 1.3);
          S.edgeLineK = 1;
        } else if (ph === 'isolated') {
          // one point out of line alone is put back; a bump several points share stays
          S.normK = 0.35;
          S.edgeK = 1;
          S.edgeN = NN;
          S.edgeLineK = 1;
          S.bumpK = 1;
          S.spikeK = 1 - sstep(2.0, 3.0, st);
        } else if (ph === 'pat') {
          S.patK = sstep(0.3, 1.0, st);
          S.contK = sstep(1.6, 2.6, st);
        } else if (ph === 'patKinds') {
          S.patK = 1;
          S.contK = 1;
          // closed and open contours lit in turn, then the side each edge faces
          S.contLit = sstep(0.4, 0.8, st) * (Math.floor(st / 1.6) % 2 ? 2 : 1);
          S.tickK = sstep(0.6, 1.4, st);
        } else if (ph === 'patStitch') {
          S.patK = 1;
          S.contK = 1;
          S.patBK = sstep(0.2, 0.8, st);
          S.patBT = sstep(0.8, 2.2, st);
          S.patBOff = 1 - sstep(4.0, 5.4, st);
          S.linkK = sstep(2.6, 3.2, st);
        } else if (ph === 'patSlide') {
          // along straight lines the picture is the same wherever B is slid
          S.patK = 1;
          S.contK = 1;
          S.patBK = 1;
          S.patBSlide = 0.2 * Math.sin(st * 1.5) * sstep(0.3, 1.0, st);
        } else if (ph === 'hls') {
          S.hlsK = sstep(0.3, 1.0, st);
          S.hlsCutK = sstep(1.2, 1.8, st);
          S.hlsN = 10 * sstep(2.0, 4.6, st);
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
          S.slip = sstep(0.8, 2.2, st);
        } else if (ph === 'slipSolve') {
          // the stitching closes the wrong pairs: image 11 ends a whole pitch from where it belongs
          S.out2 = 1;
          S.tie2 = 1;
          S.slip = 1;
          S.slipSolve = sstep(1.0, 2.6, st);
        } else if (ph === 'orderFirst') {
          // the images taken one after the other are tied first, along the order they were taken in
          S.path2K = 1;
          S.path2N = 1 + Math.min(TILES.length - 1, st * 2.6);
          S.stripOrdK = sstep(0.3, 0.9, st);
          S.stripK = 0.5 * sstep(4.6, 5.4, st);
        } else if (ph === 'byImage') {
          // one image at a time: it is tried a pitch to either side and where it was recorded, then set down
          const per = 0.7;
          const i = Math.floor(st / per);
          const f = st / per - i;
          for (let j = 0; j < TILES.length; j++) S.nomShow[j] = j < i ? 1 : (j === i ? sstep(0, 0.25, f) : 0);
          S.out2 = 1;
          if (i > 0 && i < TILES.length) {
            S.tryI = i;
            S.tryX = f < 0.3 ? -PITCH : (f < 0.58 ? PITCH : PITCH * (1 - sstep(0.58, 0.8, f)));
          }
        } else if (ph === 'finger') {
          // the same overlap paired where it belongs and one pitch off, in turn
          S.out2 = 1;
          S.tie2 = 1;
          S.slip = sstep(0.2, 0.9, st % 4.4) - sstep(2.4, 3.1, st % 4.4);
          S.slipSolve = S.slip;
        }
      },
      stitch(ph, st) {
        S.cap = 3;
        if (ph === 'before') {
          S.solveT = 0;
          S.out3 = 1;
          S.tie3 = sstep(0.2, 0.8, st);
        } else if (ph === 'tug') {
          // image 6 lined up with the image beside it, then with the one below it: never with both
          S.solveT = 0;
          S.out3 = 1;
          S.tie3 = 1;
          S.hi6K = 1;
          S.tugE = sstep(0.5, 1.4, st) - sstep(2.5, 3.4, st);
          S.tugS = sstep(2.5, 3.4, st);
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
          // image 6 shows what each model lets an image do: shift, then turn too, then shear and stretch too
          const w = (a) => Math.sin((st - a) * 2.6) * sstep(a, a + 0.4, st) * (1 - sstep(a + 2.0, a + 2.4, st));
          S.demoX = 0.16 * w(0.2);
          S.demoY = 0.1 * w(0.2);
          S.demoR = 0.16 * w(2.7);
          S.demoA = w(5.2);
        } else if (ph === 'bending') {
          S.bendK = sstep(0.5, 3.0, st);
        } else if (ph === 'gaugeFix') {
          // the shifts with their mean at zero, then the same with image 1 held still
          S.shiftK = 1;
          S.gaugeFix = sstep(2.4, 3.6, st);
          S.fixK = S.gaugeFix;
        } else if (ph === 'warpTiles') {
          S.warpK = sstep(0.4, 1.4, st) * (0.75 + 0.25 * Math.sin(st * 1.6));
        } else if (ph === 'stack') {
          // the twelve images laid on top of each other: what they share shows as one field of arrows
          S.warpK = 1;
          S.stackT = sstep(0.6, 2.4, st);
          S.warpArrK = sstep(2.8, 3.6, st);
        } else if (ph === 'unwarp') {
          S.warpK = 1 - sstep(1.0, 2.6, st);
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
      calib(ph, st) {
        S.cap = 6;
        if (ph === 'raw') {
          S.dMix = 0;
        } else if (ph === 'idea') {
          // the lines through the dots: what neighbours share
          S.dMix = 0;
          S.colK = sstep(0.5, 1.6, st);
        } else if (ph === 'film') {
          // the film: a grid bent as one affine bends the whole coordinate
          S.dMix = 0;
          S.tailK = 0.4;
          S.gridK = 1;
          S.gridAmp = 0.5 - 0.5 * Math.cos(st * 1.1);
        } else if (ph === 'bend') {
          // a straight rule beside a column of each stripe: the column is not straight
          S.dMix = 0;
          S.tailK = 0.25;
          S.colK = 0.25;
          S.hotColK = sstep(0.3, 0.9, st);
          S.rulerK = sstep(1.2, 2.0, st);
        } else if (ph === 'stripes') {
          S.dMix = 0;
          S.tailK = 0.35;
          S.colK = 0.3;
          S.hotColK = 1;
          S.stripeK = sstep(0.2, 0.8, st);
          // the arrows are drawn again and again, as the stripes are taken one after the other
          S.timeK = Math.min(3, (st * 0.55) % 4.2);
        } else if (ph === 'sweepAll') {
          S.colK = 0.5;
          sweepAll(st - 0.8);
        } else if (ph === 'leftAll') {
          // what one window across all stripes leaves, each dot coloured by the x of it: the stripes show
          S.dFrom = 'raw';
          S.dTo = 'mwAll';
          S.dMix = 1;
          S.tailK = 0.5;
          S.stripeK = 0.5;
          S.heatDot = sstep(0.5, 1.4, st);
        } else if (ph === 'sweepStripes') {
          // the windows of each stripe, from the start: a dot takes its colour once its window has passed
          S.stripeK = 0.5;
          S.heatDot = 1;
          sweepStripes(st - 0.8);
        } else if (ph === 'done') {
          S.bK = sstep(0.4, 1.0, st);
        } else if (ph === 'altDrift') {
          // the other method in short: the fences rise, the bends are taken off
          driftPlate();
          S.fenceK = sstep(0.4, 1.8, st);
          S.lineK = sstep(1.8, 2.4, st);
          S.subT = sstep(3.0, 5.0, st);
        } else if (ph === 'altRansac' || ph === 'iterate') {
          // the samples one after the other; the last one is the best and stays
          ransacPlate();
          const per = 3.4;
          const i = Math.min(ITERS.length - 1, Math.floor(st / per));
          showSample(i, st - i * per);
        } else if (ph === 'limit') {
          S.colK = 0.4;
        } else if (ph === 'winOne') {
          // one window: the holes inside it
          holdWindow(0, true);
          S.tailK = 0.6;
          S.hiWin = sstep(0.4, 1.0, st);
        } else if (ph === 'winFit') {
          // its affine: the outline settles where it fits the dots inside best
          holdWindow(0, true);
          S.tailK = 0.6;
          S.hiWin = 1;
          S.filmK = sstep(0.3, 0.8, st);
          S.filmAmp = 1 + 0.9 * Math.cos(st * 5) * Math.exp(-st * 1.1);
        } else if (ph === 'winApply') {
          // applied to the strip at its middle only
          holdWindow(0.45 * sstep(0.2, 0.4, st) + 0.45 * sstep(1.4, 2.6, st), true);
          S.tailK = 0.6;
          S.hiWin = 1;
          S.filmK = 1;
          S.midK = sstep(0.4, 1.0, st);
        } else if (ph === 'winStep') {
          // the first three windows from the bottom, slowly: each leaves its strip corrected
          const per = 2.4;
          const i = Math.min(2, Math.floor(st / per));
          const f = st / per - i;
          holdWindow(i - WIN_AT + 0.45 * sstep(0.1, 0.3, f) + 0.45 * sstep(0.4, 0.75, f) + 0.1 * sstep(0.85, 1, f));
          S.midK = 1;
          S.filmK = 1;
        } else if (ph === 'winChord') {
          // a column inside the window: nearly straight there, so the window's affine follows it
          S.dMix = 0;
          S.sweepMode = 0;
          S.sweep = (N_WIN - 1) * (0.5 - 0.5 * Math.cos(st * 0.5));
          S.winK = 1;
          S.colK = 0.3;
          S.hotColK = 1;
          S.chordK = 1;
          S.tailK = 0.3;
        } else if (ph === 'winStripes') {
          S.stripeK = 0.7;
          S.colK = 0.4;
          sweepStripes(st - 0.6);
        } else if (ph === 'winPull') {
          // the window that holds B: B is fitted like every other hole
          holdWindow(-2, true);
          S.hiWin = 1;
          S.bK = 0.6 + 0.4 * pulse(st, 4);
        } else if (ph === 'time') {
          driftPlate();
          S.tailK = 0.8;
          S.timeK = Math.min(3, (st * 0.55) % 4.2);
        } else if (ph === 'rows') {
          // one row: its holes, their mean, the post that mean becomes; then every row of every stripe
          driftPlate();
          S.tailK = 0.8;
          S.rowK = sstep(0.3, 0.9, st);
          S.rowArrK = sstep(1.0, 1.8, st);
          S.rowPostK = sstep(2.0, 2.8, st);
          S.fenceK = sstep(3.2, 4.6, st);
        } else if (ph === 'fences') {
          driftPlate();
          S.fenceK = 1;
          S.lineK = sstep(1.0, 1.8, st);
        } else if (ph === 'subtract') {
          driftPlate();
          S.fenceK = 1;
          S.lineK = 1;
          S.subT = sstep(1.6, 3.6, st);
        } else if (ph === 'restitch') {
          // the bends off, the holes as the drift step leaves them
          driftPlate();
          S.fenceK = 1;
          S.lineK = 1;
          S.subT = 1;
          S.tailK = 0.8;
          S.dMix = sstep(0.6, 2.2, st);
        } else if (ph === 'far') {
          ransacPlate();
          S.bK = sstep(0.3, 0.9, st) * (0.6 + 0.4 * pulse(st, 4));
        } else if (ph === 'sample') {
          ransacPlate();
          S.iter = 0;
          S.model = ITERS[0].g;
          S.triK = sstep(0.3, 0.9, st);
          S.gridAmp = sstep(1.2, 2.2, st);
        } else if (ph === 'apply') {
          ransacPlate();
          showSample(0, st);
        } else if (ph === 'applyB') {
          ransacPlate();
          showSample(IT_B, st);
          S.bK = 1;
        } else if (ph === 'refit') {
          ransacPlate();
          S.fitK = 1;
          S.colorK = 1;
          S.bK = sstep(0.4, 1.0, st);
        } else if (ph === 'degenerate') {
          ransacPlate();
          S.iter = 0;
          S.degK = sstep(0.3, 0.9, st);
          S.gridK = 0.25;
        } else if (ph === 'gterms') {
          // the affine found, as the film it straightens
          ransacPlate();
          S.colorK = 1;
          S.fitK = 0.5 - 0.5 * Math.cos(st * 1.1);
        }
      },
      report(ph, st) {
        S.cap = 7;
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
        } else if (ph === 'range') {
          // the row means with their largest and smallest value marked
          S.arrow8 = 0;
          S.wallK = 1;
          S.rangeK = sstep(0.5, 1.3, st);
        } else if (ph === 'grid') {
          S.arrow8 = 0;
          S.heatK = 1 - sstep(0.5, 1.4, st);
          S.cellK = sstep(0.5, 1.4, st);
        } else if (ph === 'size') {
          S.heatK = 0;
          S.arrow8 = 0.15;
          S.mark8 = 1;
        }
      },
      recap(ph, st) {
        if (ph === 'lanes') S.laneK = sstep(0.2, 1.2, st);
      },
      idle() { }
    };
    // LOOPS (20-content.js): the seconds a beat's motion takes, by 'director.phase'. The motion then rests for
    // LOOP_REST seconds and plays again, so that a reader who read the sentence first still sees it; with
    // reduced motion it plays once.
    const direct = () => {
      resetS();
      const run = g.sel && DIRECT[g.dir] ? g.dir : null;
      const loop = run ? LOOPS[g.dir + '.' + g.ph] : 0;
      g.lt = loop && !g.calm ? g.st % (loop + LOOP_REST) : g.st;
      if (run) {
        S.cap = DIR_LV[run] != null ? DIR_LV[run] : 99;
        DIRECT[run](g.ph, g.lt, g.ct);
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
    // the two observations of A one by one: image 6's (the upper one) at its top, image 11's at its bottom
    ancFn('obsA6', () => V(posN[obsA[0].k * 3], LVY(2) + TOP + 0.01, posN[obsA[0].k * 3 + 2] - CR));
    ancFn('obsA11', () => V(posN[obsA[1].k * 3], LVY(2) + TOP + 0.01, posN[obsA[1].k * 3 + 2] + CR));
