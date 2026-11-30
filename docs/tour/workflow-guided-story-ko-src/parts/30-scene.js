  // =====================================================================
  // 3D scene: the processing steps as a stack of plates, from the photomask at the bottom to the
  // registration error at the top. Every plate shows the same patch of the mask (the twelve images of the
  // running example), as far as the data has been processed at that step, so that a hole sits at the same
  // place on every plate and contact A can be followed up the stack. Every frame the beat's director fills
  // S, apply() writes S into the meshes, and the close-ups read the same S.
  // Design (X, Y) lies flat on a plate: x = X, z = −Y. Errors are nm, drawn many times larger than they
  // are (each plate has its own factor).
  // =====================================================================
  function createLmScene(canvas, vp, onPick) {
    const T = window.THREE;
    if (T.ColorManagement && 'legacyMode' in T.ColorManagement) T.ColorManagement.legacyMode = false;
    const BG = 0x0c0e12;

    const renderer = new T.WebGLRenderer({ canvas: canvas, antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputEncoding = T.sRGBEncoding;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.setClearColor(BG, 1);

    const g = {
      time: 0, ct: 0, st: 0, dir: null, ph: 0, emph: null, view: null, focus: false, sel: null, spot: null,
      hover: null, hoverReq: null, hoverPt: null, labelsOn: false, autoRotate: false, vw: 1, vh: 1,
      cmdN: undefined, flyN: undefined, replayN: undefined, manual: false, onFrame: null,
      room: null, dock: null, calm: false
    };

    const scene = new T.Scene();
    scene.fog = new T.Fog(BG, 40, 100);
    const camera = new T.PerspectiveCamera(36, 1, 0.02, 220);

    const V = (x, y, z) => new T.Vector3(x, y, z);
    const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
    const lerp = (a, b, t) => a + (b - a) * t;
    const ease = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
    const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
    const hash = (a, b, c) => { const s = Math.sin(a * 127.1 + b * 311.7 + c * 74.7) * 43758.5453; return s - Math.floor(s); };

    // ---------- environment & light (as in the EUV page) ----------
    const pmrem = new T.PMREMGenerator(renderer);
    const envScene = new T.Scene();
    envScene.add(new T.Mesh(new T.BoxGeometry(40, 24, 40), new T.MeshBasicMaterial({ color: 0x1c2029, side: T.BackSide })));
    const lampW = new T.MeshBasicMaterial({ color: 0xffffff });
    lampW.color.setRGB(4.5, 4.5, 4.6);
    const lampC = new T.MeshBasicMaterial({ color: 0xffffff });
    lampC.color.setRGB(1.4, 1.6, 3.0);
    [[0, 11.6, 0, 18, 0.2, 6, lampW], [-19.6, 6, 4, 0.2, 5, 14, lampC], [19.6, 4, -4, 0.2, 3, 12, lampW], [0, 2.5, 19.6, 14, 2, 0.2, lampC]].forEach((p) => {
      const m = new T.Mesh(new T.BoxGeometry(p[3], p[4], p[5]), p[6]);
      m.position.set(p[0], p[1], p[2]);
      envScene.add(m);
    });
    scene.environment = pmrem.fromScene(envScene, 0.04).texture;
    pmrem.dispose();
    scene.add(new T.HemisphereLight(0xe2e8ff, 0x1a1d23, 0.45));
    const keyLight = new T.DirectionalLight(0xffffff, 1.3);
    keyLight.position.set(9, 16, 12);
    scene.add(keyLight);
    const rimLight = new T.DirectionalLight(0xb9c3ff, 0.5);
    rimLight.position.set(-12, 7, -10);
    scene.add(rimLight);

    // ---------- layout ----------
    const PLACES = ['mask', 'tiles', 'nominal', 'stitched', 'design', 'pairs', 'drift', 'ransac', 'report'];
    const NLV = PLACES.length;
    const LS = 2.2;                       // height between plates
    const LVY = (k) => k * LS;
    const PW = 7.6;                       // plate width (x) and depth (z)
    const PD = 10.2;
    const TOP = 0.045;                    // the plate's top surface above its level
    const SPR = 2.45;                     // image spacing on the images' plate (spread so that none overlaps)
    // where a design point lies on plate k, h above its surface
    const at = (X, Y, k, h) => V(X, LVY(k) + TOP + (h || 0), -Y);
    const spreadXY = (t) => [(t.s - 1) * SPR, (t.r - 1.5) * SPR];
    // a point of image t (design X, Y) on the images' plate
    const onTile = (t, X, Y) => { const s = spreadXY(t); return [X - t.X + s[0], Y - t.Y + s[1]]; };
    // How much larger than life the errors are drawn, in scene units per nm (1 unit is 1280 nm, so 0.012
    // is 15 times, 0.075 about 100 times, 0.3 about 400 times).
    const KS = 0.012;                     // the mask and the stitching plates (errors of a few nm)
    const KREC = 0.04;                    // the mask: an image's true place against its recorded one
    const KA = 0.085;                     // stitching: the arrows of the images' shifts
    const KP = 0.075;                     // pairs: SEM − design
    const K7 = 0.15;                      // RANSAC: SEM − design, larger so that the 0.5 nm circles can be seen
    const KR = 0.3;                       // report: the residual
    const KD = 0.5;                       // drift fences: height per nm
    const KW = 2.0;                       // report profiles: height per nm
    const T5 = TILES[5];                  // image 6, the image the detection chapter looks at
    const AX = CON[IA].X;
    const AY = CON[IA].Y;
    const BX = CON[IB].X;
    const BY = CON[IB].Y;
    // contact A's place in image 6 and in image 11 on the images' plate, and B's in image 7
    const A1 = onTile(T5, AX, AY);
    const A1b = onTile(TILES[10], AX, AY);
    const TB = TILES[OBS.find((o) => o.c === IB).t];
    const B1 = onTile(TB, BX, BY);
    const MOS = { x0: -2.925, x1: 2.925, y0: -3.825, y1: 3.825 };

    // ---------- materials: each belongs to a group and a level; groups outside the beat's set fade ----------
    const mats = [];
    const reg = (m, grp, lv) => {
      m.userData.grp = grp;
      m.userData.lv = lv == null ? -1 : lv;
      m.userData.o0 = m.opacity;
      m.userData.solid = !m.transparent;
      m.userData.d0 = m.depthWrite;
      m.userData.f = 1;
      m.userData.k = 1;
      mats.push(m);
      return m;
    };
    // Groups kept bright in each beat: a level's contents (named by its place) and its plate (p0 … p8).
    // Plates above the subject's level vanish (S.cap), so that the camera looks down on the subject.
    const EMPH = {
      mask: ['mask', 'p0', 'beam'],
      tiles: ['tiles', 'p1'],
      nominal: ['nominal', 'p2'],
      place: ['nominal', 'p2', 'tiles', 'p1'],
      stitched: ['stitched', 'p3'],
      design: ['design', 'p4'],
      pairs: ['pairs', 'p5'],
      drift: ['drift', 'p6'],
      ransac: ['ransac', 'p7'],
      report: ['report', 'p8'],
      flowA: ['laneA', 'mask', 'tiles', 'nominal', 'stitched', 'design', 'pairs', 'drift', 'ransac', 'report', 'p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8'],
      recapLow: ['mask', 'tiles', 'p0', 'p1'],
      recapMid: ['nominal', 'stitched', 'p2', 'p3'],
      recapHigh: ['design', 'pairs', 'drift', 'p4', 'p5', 'p6'],
      recapTop: ['ransac', 'report', 'p7', 'p8']
    };
    const DIM = 0.1;
    const DIMG = { p0: 0.45, p1: 0.45, p2: 0.45, p3: 0.45, p4: 0.45, p5: 0.45, p6: 0.45, p7: 0.45, p8: 0.45, beam: 0, laneA: 0 };
    const lvF = new Float32Array(NLV).fill(1);   // how present each level is (for the pick regions)
    const fadeMats = (dt) => {
      const on = g.focus && g.sel;
      const set = on ? (S.emph || g.emph) : null;
      const keep = set && EMPH[set] ? EMPH[set] : null;
      const cap = on ? S.cap : 99;
      const a = Math.min(1, dt * 5);
      lvF.fill(0);
      mats.forEach((m) => {
        const ud = m.userData;
        let target = 1;
        if (ud.lv > cap) target = 0;
        else if (keep && keep.indexOf(ud.grp) < 0) target = DIMG[ud.grp] != null ? DIMG[ud.grp] : DIM;
        ud.f += (target - ud.f) * a;
        if (Math.abs(ud.f - target) < 0.003) ud.f = target;
        if (ud.lv >= 0 && /^p\d$/.test(ud.grp)) lvF[ud.lv] = Math.max(lvF[ud.lv], ud.f);
        const op = ud.o0 * ud.f * ud.k;
        const tr = !ud.solid || op < 0.995;
        if (m.transparent !== tr) {
          m.transparent = tr;
          m.depthWrite = ud.solid && !tr ? ud.d0 : (ud.solid ? false : ud.d0);
          m.needsUpdate = true;
        }
        m.opacity = op;
        m.visible = op > 0.004;
      });
    };
    const basic = (grp, lv, o) => reg(new T.MeshBasicMaterial(Object.assign({ color: 0xffffff, toneMapped: false }, o || {})), grp, lv);
    const glow = (grp, lv, color, op) => reg(new T.MeshBasicMaterial({ color: color, transparent: true, opacity: op, blending: T.AdditiveBlending, depthWrite: false, side: T.DoubleSide, toneMapped: false }), grp, lv);
    const flat = (grp, lv, color, op) => reg(new T.MeshBasicMaterial({ color: color, transparent: op < 1, opacity: op, depthWrite: op >= 1, side: T.DoubleSide, toneMapped: false }), grp, lv);
    const lineMat = (grp, lv, color, op) => reg(new T.LineBasicMaterial({ color: color, transparent: true, opacity: op, toneMapped: false }), grp, lv);
    const dashMat = (grp, lv, color, op, d) => reg(new T.LineDashedMaterial({ color: color, transparent: true, opacity: op, dashSize: d || 0.08, gapSize: (d || 0.08) * 0.7, toneMapped: false }), grp, lv);
    const solid = (grp, lv, color, o) => reg(new T.MeshStandardMaterial(Object.assign({ color: color, roughness: 0.55, metalness: 0.15 }, o || {})), grp, lv);

    const canvasTex = (w, h, paint) => {
      const cv = document.createElement('canvas');
      cv.width = w;
      cv.height = h;
      const ctx = cv.getContext('2d');
      paint(ctx, w, h);
      const t = new T.CanvasTexture(cv);
      t.encoding = T.sRGBEncoding;
      t.anisotropy = 4;
      return t;
    };

    // ---------- geometry helpers ----------
    const ANCH = {};
    const anc = (key, p, obj) => { ANCH[key] = { p: p.clone(), obj: obj || null }; };
    const ancFn = (key, fn) => { ANCH[key] = { fn: fn }; };
    const dummy = new T.Object3D();
    const tmpC = new T.Color();
    const flatGeo = (geo) => { geo.rotateX(-Math.PI / 2); return geo; };
    const discGeo = (r, n) => flatGeo(new T.CircleGeometry(r, n || 18));
    const ringGeo = (r0, r1) => flatGeo(new T.RingGeometry(r0, r1, 32));
    const inst = (geo, mat, n) => {
      const m = new T.InstancedMesh(geo, mat, n);
      m.frustumCulled = false;
      for (let i = 0; i < n; i++) m.setColorAt(i, tmpC.setRGB(1, 1, 1));
      scene.add(m);
      return m;
    };
    const putInst = (m, i, x, y, z, sx, rotY, sz) => {
      dummy.position.set(x, y, z);
      dummy.rotation.set(0, rotY || 0, 0);
      dummy.scale.set(sx, 1, sz == null ? sx : sz);
      dummy.updateMatrix();
      m.setMatrixAt(i, dummy.matrix);
    };
    // a line whose points apply() rewrites (n points; segments: pairs of points)
    const liveLine = (n, mat, segments, loop) => {
      const geo = new T.BufferGeometry();
      geo.setAttribute('position', new T.BufferAttribute(new Float32Array(n * 3), 3));
      const ln = segments ? new T.LineSegments(geo, mat) : (loop ? new T.LineLoop(geo, mat) : new T.Line(geo, mat));
      ln.frustumCulled = false;
      scene.add(ln);
      return ln;
    };
    const setPts = (ln, pts) => {
      const a = ln.geometry.attributes.position.array;
      pts.forEach((p, i) => { a[i * 3] = p.x; a[i * 3 + 1] = p.y; a[i * 3 + 2] = p.z; });
      ln.geometry.attributes.position.needsUpdate = true;
      ln.geometry.setDrawRange(0, pts.length);
      if (ln.material.isLineDashedMaterial) ln.computeLineDistances();
    };
    const rectPts = (x0, z0, x1, z1, y) => [V(x0, y, z0), V(x1, y, z0), V(x1, y, z1), V(x0, y, z1)];
    const staticLine = (pts, mat, loop) => {
      const ln = new (loop ? T.LineLoop : T.Line)(new T.BufferGeometry().setFromPoints(pts), mat);
      if (mat.isLineDashedMaterial) ln.computeLineDistances();
      scene.add(ln);
      return ln;
    };
    // An arrow lying on a plate: a shaft scaled to the length and a head of fixed size at the tip.
    const shaftGeo = flatGeo(new T.PlaneGeometry(1, 1)).translate(0.5, 0, 0);
    const headShape = new T.Shape();
    headShape.moveTo(0, 0);
    headShape.lineTo(-1, 0.5);
    headShape.lineTo(-1, -0.5);
    headShape.lineTo(0, 0);
    const headGeo = flatGeo(new T.ShapeGeometry(headShape));
    const arrowSet = (n, mat, w, hd) => ({ shaft: inst(shaftGeo, mat, n), head: inst(headGeo, mat, n), w: w, hd: hd });
    const putArrow = (A, i, x, y, z, dx, dz) => {
      const len = Math.hypot(dx, dz);
      const rot = Math.atan2(-dz, dx);
      const h = Math.min(A.hd, len * 0.6);
      putInst(A.shaft, i, x, y, z, Math.max(1e-4, len - h * 0.8), rot, A.w);
      putInst(A.head, i, x + dx, y + 0.001, z + dz, h, rot, h * 0.9);
    };
    const colArrow = (A, i, c) => { A.shaft.setColorAt(i, c); A.head.setColorAt(i, c); };
    const doneArrows = (A) => {
      [A.shaft, A.head].forEach((m) => {
        m.instanceMatrix.needsUpdate = true;
        if (m.instanceColor) m.instanceColor.needsUpdate = true;
      });
    };
    const octShape = (r) => {
      const s = new T.Shape();
      for (let i = 0; i < 8; i++) {
        const a = Math.PI / 8 + i * Math.PI / 4;
        if (i) s.lineTo(r * Math.cos(a), r * Math.sin(a));
        else s.moveTo(r * Math.cos(a), r * Math.sin(a));
      }
      return s;
    };
    const octGeo = flatGeo(new T.ShapeGeometry(octShape(CR)));

    // ---------- the plates ----------
    const plates = [];
    const plateEdgeMats = [];
    const plateGeo = new T.BoxGeometry(PW, 0.08, PD);
    const plateEdge = new T.EdgesGeometry(plateGeo);
    for (let k = 0; k < NLV; k++) {
      const grp = 'p' + k;
      const m = new T.Mesh(plateGeo, solid(grp, k, k === 0 ? 0x2a3140 : 0x141922, { roughness: 0.7 }));
      m.position.set(0, LVY(k), 0);
      scene.add(m);
      plates.push(m);
      plateEdgeMats.push(lineMat(grp, k, 0x4a5366, 0.7));
      const e = new T.LineSegments(plateEdge, plateEdgeMats[k]);
      e.position.copy(m.position);
      scene.add(e);
      anc('L' + k + 'e', V(PW / 2, LVY(k), 0));
      anc('L' + k + 'w', V(-PW / 2, LVY(k), PD / 2));
    }
    // the levels' own anchors: the east edge, where the note meets a whole plate
    ['maskE', 'tilesE', 'nomE', 'stE', 'desE', 'parE', 'drE', 'raE', 'reE'].forEach((key, k) => anc(key, V(PW / 2 - 0.35, LVY(k) + TOP, -0.6)));
    anc('towerE', V(PW / 2, LVY(4), 0));
    // the two halves of the work, named at the front-left corners of the plates in the middle of each half
    anc('half1', V(-PW / 2, LVY(1.5), PD / 2));
    anc('half2', V(-PW / 2, LVY(6), PD / 2));

    // ---------- 0. the photomask, the images' footprints and the beam ----------
    const MW = PW - 0.5;
    const MD = PD - 0.5;
    const maskTex = canvasTex(64, 64, (ctx, w, h) => {
      const gr = ctx.createLinearGradient(0, 0, w, h);
      gr.addColorStop(0, '#7d8592');
      gr.addColorStop(1, '#a9b0bb');
      ctx.fillStyle = gr;
      ctx.fillRect(0, 0, w, h);
    });
    const maskTop = new T.Mesh(flatGeo(new T.PlaneGeometry(MW, MD)), basic('mask', 0, { map: maskTex }));
    maskTop.position.set(0, LVY(0) + TOP + 0.002, 0);
    scene.add(maskTop);
    // The holes are discs rather than paint on the plate, so that they stay sharp in a close view. B is made
    // off its design place (drawn 15 times larger); every other hole's error is too small to see at that scale.
    const B_OFF = [KS * B_TRUE[0], KS * B_TRUE[1]];
    const holeXY = [];
    for (let j = -17; j <= 17; j++) {
      for (let i = -12; i <= 12; i++) {
        const X = r3(0.1 + PITCH * i);
        const Y = r3(0.1 + PITCH * j);
        if (Math.abs(X) > MW / 2 - 0.15 || Math.abs(Y) > MD / 2 - 0.15) continue;
        const isB = Math.abs(X - BX) < 0.01 && Math.abs(Y - BY) < 0.01;
        holeXY.push(isB ? [X + B_OFF[0], Y + B_OFF[1]] : [X, Y]);
      }
    }
    const maskHoles = inst(discGeo(CR, 28), basic('mask', 0, { color: 0x161b24 }), holeXY.length);
    holeXY.forEach((p, i) => putInst(maskHoles, i, p[0], LVY(0) + TOP + 0.004, -p[1], 1));
    // B's design place: its outline, and the arrow from there to the hole as made
    const bDesignMat = lineMat('mask', 0, 0x6cc8ff, 1);
    const bDesign = new T.LineLoop(new T.BufferGeometry().setFromPoints(Array.from({ length: 8 }, (_, i) => {
      const a = Math.PI / 8 + i * Math.PI / 4;
      return at(BX + CR * Math.cos(a), BY + CR * Math.sin(a), 0, 0.006);
    })), bDesignMat);
    scene.add(bDesign);
    const bDesignFillMat = glow('mask', 0, 0x6cc8ff, 0.2);
    const bDesignFill = new T.Mesh(octGeo, bDesignFillMat);
    bDesignFill.position.copy(at(BX, BY, 0, 0.005));
    scene.add(bDesignFill);
    const bArrow = arrowSet(1, basic('mask', 0, { color: 0xffd36e }), 0.007, 0.02);
    putArrow(bArrow, 0, BX, LVY(0) + TOP + 0.008, -BY, B_OFF[0], -B_OFF[1]);
    doneArrows(bArrow);
    anc('maskB', at(BX + B_OFF[0], BY + B_OFF[1] - CR, 0, 0.004));
    anc('desOutB', at(BX, BY + CR, 0, 0.006));
    // Footprints of the twelve images, their numbers, and the order they were taken in. A footprint is drawn
    // at the image's recorded place; S.recK moves it to where the image really was (the stage error, drawn
    // larger), while the dashed frames keep the recorded places.
    const fpMatA = TILES.map(() => glow('mask', 0, 0xf2c265, 0.16));
    const fps = TILES.map((t, i) => {
      const f = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), fpMatA[i]);
      scene.add(f);
      const l = staticLine(rectPts(-TS / 2, -TS / 2, TS / 2, TS / 2, 0), lineMat('mask', 0, 0xf2c265, 0.9), true);
      return { f: f, l: l };
    });
    const fpAt = (t, k) => [t.X + KREC * STAGE[t.i][0] * k, t.Y + KREC * STAGE[t.i][1] * k];
    const recMat = dashMat('mask', 0, 0xf2f4f8, 0.85, 0.09);
    TILES.forEach((t) => staticLine(rectPts(t.X - TS / 2, -t.Y - TS / 2, t.X + TS / 2, -t.Y + TS / 2, LVY(0) + TOP + 0.017), recMat, true));
    // the image whose two frames the tour names: the top-left one, whose stage error is the largest
    const TREC = TILES[3];
    anc('fpRec', at(TREC.X + 0.5, TREC.Y + TS / 2, 0, 0.017));
    ancFn('fpAct', () => { const p = fpAt(TREC, S.recK); return at(p[0] - TS / 2, p[1] - 0.3, 0, 0.017); });
    const numMats = TILES.map((t, i) => basic('mask', 0, {
      transparent: true, depthWrite: false,
      map: canvasTex(128, 128, (ctx, w, h) => {
        ctx.fillStyle = 'rgba(12,14,19,0.78)';
        ctx.beginPath();
        ctx.arc(64, 64, 52, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#F2C265';
        ctx.lineWidth = 5;
        ctx.stroke();
        ctx.font = '700 62px ' + FONT;
        ctx.fillStyle = '#FFF4D8';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(i + 1), 64, 68);
      })
    }));
    const nums = TILES.map((t, i) => {
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(0.56, 0.56)), numMats[i]);
      m.position.copy(at(t.X, t.Y, 0, 0.03));
      scene.add(m);
      return m;
    });
    const pathMat = lineMat('mask', 0, 0xffe2a0, 0.9);
    const path = staticLine(TILES.map((t) => at(t.X, t.Y, 0, 0.025)), pathMat);
    [0, 1, 2].forEach((s) => anc('fpS' + s, at((s - 1) * STEP, MOS.y1, 0, 0.02)));
    // the SEM's column and its beam
    const beamMat = glow('beam', 0, 0xb9c3ff, 0.28);
    const beam = new T.Mesh(new T.ConeGeometry(0.42, 2.6, 28, 1, true), beamMat);
    beam.rotation.x = Math.PI;
    scene.add(beam);
    const colMat = solid('beam', 0, 0x3a4252, { metalness: 0.6, roughness: 0.35 });
    const column = new T.Mesh(new T.CylinderGeometry(0.36, 0.5, 1.3, 32), colMat);
    scene.add(column);
    const spotMat = glow('beam', 0, 0xffffff, 0.6);
    const spot = new T.Mesh(discGeo(0.12, 24), spotMat);
    scene.add(spot);

    // ---------- 1. the SEM images ----------
    // Each image is painted pixel by pixel as the SEM shows a contact hole: a dark hole with a bright rim
    // on a grey background, with noise. 256 px stand for an image's 2048 (drawn pixels are 8 real ones).
    const NPX = 256;
    const PXU = TS / NPX;
    const semVal = (d) => (d < CR ? 40 + 175 * Math.exp(-Math.pow((d - CR) / 0.012, 2)) : 96 + 120 * Math.exp(-Math.pow((d - CR) / 0.014, 2)));
    const paintTile = (t, mode) => canvasTex(NPX, NPX, (ctx, w, h) => {
      const img = ctx.createImageData(w, h);
      for (let py = 0; py < h; py++) {
        for (let px = 0; px < w; px++) {
          const X = t.X - TS / 2 + (px + 0.5) * PXU;
          const Y = t.Y + TS / 2 - (py + 0.5) * PXU;
          const gx = 0.1 + PITCH * Math.round((X - 0.1) / PITCH);
          const gy = 0.1 + PITCH * Math.round((Y - 0.1) / PITCH);
          const d = Math.hypot(X - gx, Y - gy);
          let v = semVal(d);
          const n = (hash(px, py, t.i) + hash(py, px, t.i + 7) - 1) * 46;
          v += mode === 'clean' ? n * 0.12 : n;
          const i4 = (py * w + px) * 4;
          if (mode === 'mask') {
            const on = semVal(d) < 70;
            img.data[i4] = on ? 214 : 18;
            img.data[i4 + 1] = on ? 208 : 21;
            img.data[i4 + 2] = on ? 255 : 28;
          } else {
            const c = clamp(Math.round(v), 0, 255);
            img.data[i4] = c;
            img.data[i4 + 1] = c;
            img.data[i4 + 2] = Math.min(255, c + 6);
          }
          img.data[i4 + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    });
    const pixelated = (tex) => { tex.magFilter = T.NearestFilter; return tex; };
    const tileMeshes = TILES.map((t) => {
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), basic('tiles', 1, { map: pixelated(paintTile(t, 'raw')) }));
      const s = spreadXY(t);
      m.position.copy(at(s[0], s[1], 1, 0.004));
      scene.add(m);
      staticLine(rectPts(s[0] - TS / 2, -s[1] - TS / 2, s[0] + TS / 2, -s[1] + TS / 2, LVY(1) + TOP + 0.006), lineMat('tiles', 1, 0x8b93a3, 0.7), true);
      return m;
    });
    const s5 = spreadXY(T5);
    // image 6 thresholded, and denoised, laid over it
    const maskOverMat = basic('tiles', 1, { map: pixelated(paintTile(T5, 'mask')), transparent: true, opacity: 1, depthWrite: false });
    const maskOver = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), maskOverMat);
    maskOver.position.copy(at(s5[0], s5[1], 1, 0.008));
    scene.add(maskOver);
    const cleanOverMat = basic('tiles', 1, { map: pixelated(paintTile(T5, 'clean')), transparent: true, opacity: 1, depthWrite: false });
    const cleanOver = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), cleanOverMat);
    cleanOver.position.copy(at(s5[0], s5[1], 1, 0.007));
    scene.add(cleanOver);
    anc('t6E', V(s5[0] + TS / 2, LVY(1) + TOP, -s5[1]));
    anc('t6N', V(s5[0], LVY(1) + TOP, -s5[1] - TS / 2));
    // holes image 6 cuts at its edges, ringed where they are dropped
    const cutMat = basic('tiles', 1, { color: 0xff6b6b, transparent: true, depthWrite: false });
    const cutRing = inst(ringGeo(CR + 0.012, CR + 0.03), cutMat, CUT[5].length);
    CUT[5].forEach((p, i) => {
      const q = onTile(T5, p[0], p[1]);
      putInst(cutRing, i, q[0], LVY(1) + TOP + 0.012, -q[1], 1);
    });
    const cutPick = CUT[5].reduce((b, p) => (p[0] > b[0] || (p[0] === b[0] && p[1] > b[1]) ? p : b), CUT[5][0]);
    const cutQ = onTile(T5, cutPick[0], cutPick[1]);
    anc('cut6', V(cutQ[0] + CR + 0.03, LVY(1) + TOP, -cutQ[1]));
    // the centres found, on every image
    const dotGeo = discGeo(0.026, 14);
    const dotMat = basic('tiles', 1, { color: 0x7fe0b0 });
    const dots1 = inst(dotGeo, dotMat, OBS.length);
    // contact A in image 6, up close: the pixel outline of the threshold, the normals along which the edge
    // is searched, the refined edge and the centre
    const stairPts = (n) => {
      // the boundary of the pixels (of size PXU / n) whose centres lie within the threshold's radius
      const r = (CR - 0.016);
      const pu = PXU / n;
      const rows = [];
      for (let j = -Math.ceil(r / pu) - 1; j <= Math.ceil(r / pu) + 1; j++) {
        const yc = (j + 0.5) * pu;
        if (Math.abs(yc) >= r) continue;
        const half = Math.sqrt(r * r - yc * yc);
        const i0 = Math.ceil(-half / pu - 0.5);
        const i1 = Math.floor(half / pu - 0.5);
        if (i1 >= i0) rows.push([j, i0, i1]);
      }
      const pts = [];
      rows.forEach((q) => { pts.push([(q[2] + 1) * pu, q[0] * pu], [(q[2] + 1) * pu, (q[0] + 1) * pu]); });
      rows.slice().reverse().forEach((q) => { pts.push([q[1] * pu, (q[0] + 1) * pu], [q[1] * pu, q[0] * pu]); });
      return pts.map((p) => V(A1[0] + p[0], LVY(1) + TOP + 0.012, -A1[1] + p[1]));
    };
    const stairMat = lineMat('tiles', 1, 0xffb46e, 1);
    const stair = staticLine(stairPts(1), stairMat, true);
    const fineMat = lineMat('tiles', 1, 0xffb46e, 1);
    const stairFine = staticLine(stairPts(4), fineMat, true);
    const RE = CR - 0.01;   // the refined edge: where the brightness passes the middle of hole and rim
    const smoothMat = lineMat('tiles', 1, 0x7fe0b0, 1);
    const smooth = staticLine(Array.from({ length: 64 }, (_, i) => V(A1[0] + RE * Math.cos(i * Math.PI / 32), LVY(1) + TOP + 0.014, -A1[1] + RE * Math.sin(i * Math.PI / 32))), smoothMat, true);
    const normMat = lineMat('tiles', 1, 0xf2f4f8, 0.85);
    const normPts = [];
    for (let i = 0; i < 16; i++) {
      const a = i * Math.PI / 8;
      const r0 = CR - 0.016 - 5 * PXU * 0.55;
      const r1 = CR - 0.016 + 5 * PXU * 0.75;
      normPts.push(V(A1[0] + r0 * Math.cos(a), LVY(1) + TOP + 0.013, -A1[1] + r0 * Math.sin(a)), V(A1[0] + r1 * Math.cos(a), LVY(1) + TOP + 0.013, -A1[1] + r1 * Math.sin(a)));
    }
    const norms = new T.LineSegments(new T.BufferGeometry().setFromPoints(normPts), normMat);
    scene.add(norms);
    const crossMat = basic('tiles', 1, { color: 0x7fe0b0 });
    const cross = new T.Group();
    [0, 1].forEach((k) => {
      const b = new T.Mesh(flatGeo(new T.PlaneGeometry(k ? 0.0035 : 0.03, k ? 0.03 : 0.0035)), crossMat);
      cross.add(b);
    });
    cross.position.copy(at(A1[0], A1[1], 1, 0.016));
    scene.add(cross);
    anc('zoomC', V(A1[0] + RE, LVY(1) + TOP + 0.014, -A1[1]));
    // contours (any shape): closed around every whole hole, open where an image's edge cuts one
    const contPts = [];
    const ringAt = (cx, cy, a0, a1, keep) => {
      for (let i = 0; i < 40; i++) {
        const t0 = a0 + (a1 - a0) * i / 40;
        const t1 = a0 + (a1 - a0) * (i + 1) / 40;
        const p0 = [cx + RE * Math.cos(t0), cy + RE * Math.sin(t0)];
        const p1 = [cx + RE * Math.cos(t1), cy + RE * Math.sin(t1)];
        if (keep(p0) && keep(p1)) contPts.push(V(p0[0], LVY(1) + TOP + 0.012, -p0[1]), V(p1[0], LVY(1) + TOP + 0.012, -p1[1]));
      }
    };
    const in5 = (p) => Math.abs(p[0] - s5[0]) <= TS / 2 && Math.abs(p[1] - s5[1]) <= TS / 2;
    T5.obs.forEach((k) => { const q = onTile(T5, CON[OBS[k].c].X, CON[OBS[k].c].Y); ringAt(q[0], q[1], 0, 2 * Math.PI, in5); });
    CUT[5].forEach((p) => { const q = onTile(T5, p[0], p[1]); ringAt(q[0], q[1], 0, 2 * Math.PI, in5); });
    const contMat = lineMat('tiles', 1, 0xd6d0ff, 1);
    const contours = new T.LineSegments(new T.BufferGeometry().setFromPoints(contPts), contMat);
    scene.add(contours);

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
    // the overlaps of neighbouring images, as bands
    const stripMat = glow('nominal', 2, 0xffe2a0, 0.22);
    const strips = [];
    TILES.forEach((a) => TILES.forEach((b) => {
      if (b.i <= a.i || Math.abs(a.X - b.X) + Math.abs(a.Y - b.Y) > STEP + 0.01) return;
      const x0 = Math.max(a.X, b.X) - TS / 2;
      const x1 = Math.min(a.X, b.X) + TS / 2;
      const y0 = Math.max(a.Y, b.Y) - TS / 2;
      const y1 = Math.min(a.Y, b.Y) + TS / 2;
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(x1 - x0, y1 - y0)), stripMat);
      m.position.copy(at((x0 + x1) / 2, (y0 + y1) / 2, 2, 0.003));
      scene.add(m);
      strips.push(m);
    }));
    // the two places contact A was seen in, ringed
    const ringAMat = basic('nominal', 2, { color: 0xffd36e, transparent: true, depthWrite: false });
    const ringA2 = inst(ringGeo(0.04, 0.05), ringAMat, 2);
    const ringA3Mat = basic('stitched', 3, { color: 0xffd36e, transparent: true, depthWrite: false });
    const ringA3 = inst(ringGeo(0.04, 0.05), ringA3Mat, 2);
    // the images' shifts on the stitched plate, as arrows from the images' centres
    const shiftMat = basic('stitched', 3, { color: 0xf2f4f8, transparent: true, depthWrite: false });
    const shiftArr = arrowSet(TILES.length, shiftMat, 0.05, 0.19);
    // inside images 6 and 11, either side of the overlap where A lies (in the close view of it)
    anc('nom6', at(AX - 0.42, AY + 0.3, 2, 0));
    anc('nom10', at(AX + 0.48, AY + 0.3, 2, 0));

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

    // ---------- 6. the drift fences: per stripe, the row means of dx along y ----------
    const FCOL = [0xa99bff, 0x8fd3ff, 0xf2a65a];
    const FB = 0.9;   // the fences' zero line, above the plate
    const fenceSets = FENCE.map((f, s) => {
      const n = f.rows.length;
      const ribGeo = new T.BufferGeometry();
      ribGeo.setAttribute('position', new T.BufferAttribute(new Float32Array(n * 2 * 3), 3));
      const idx = [];
      for (let i = 0; i < n - 1; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
      ribGeo.setIndex(idx);
      const rib = new T.Mesh(ribGeo, glow('drift', 6, FCOL[s], 0.22));
      rib.frustumCulled = false;
      scene.add(rib);
      const curve = liveLine(n, lineMat('drift', 6, FCOL[s], 1), false);
      const base = staticLine([at((s - 1) * STEP, f.rows[0][0], 6, FB), at((s - 1) * STEP, f.rows[n - 1][0], 6, FB)], lineMat('drift', 6, 0x6b7586, 0.8));
      const line = staticLine(f.rows.map((r) => at((s - 1) * STEP, r[0], 6, FB + KD * (LINE_X[0] + LINE_X[1] * r[0]))), dashMat('drift', 6, 0xffffff, 0.75, 0.1));
      // posts at the two ends, so that a fence reads as standing on the plate
      const posts = staticLine([at((s - 1) * STEP, f.rows[0][0], 6, 0), at((s - 1) * STEP, f.rows[0][0], 6, FB + 0.8), at((s - 1) * STEP, f.rows[n - 1][0], 6, FB + 0.8), at((s - 1) * STEP, f.rows[n - 1][0], 6, 0)], lineMat('drift', 6, 0x4a5366, 0.8));
      anc('fenceS' + s, at((s - 1) * STEP, f.rows[n - 1][0], 6, FB + 0.8));
      anc('st6S' + s, at((s - 1) * STEP, MOS.y1, 6, 0.02));
      return { rib: rib, curve: curve, base: base, line: line, posts: posts, n: n };
    });
    const stripeBand = [0, 1, 2].map((s) => {
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, MOS.y1 - MOS.y0)), glow('drift', 6, FCOL[s], 0.07));
      m.position.copy(at((s - 1) * STEP, 0, 6, 0.003 + s * 0.0005));
      scene.add(m);
      return m;
    });
    // the holes of the three stripes, and the order each stripe was taken in as an arrow along it
    const dot6 = inst(discGeo(0.024, 12), basic('drift', 6, { color: 0x8b93a3, transparent: true, depthWrite: false }), CON.length);
    CON.forEach((c) => putInst(dot6, c.k, c.X, LVY(6) + TOP + 0.006, -c.Y, 1));
    const timeMat = basic('drift', 6, { color: 0xf2f4f8, transparent: true, depthWrite: false });
    const timeArr = arrowSet(3, timeMat, 0.05, 0.24);
    // fence 2's widest bend, where the note about bends points
    {
      const f = FENCE[2];
      let k = 0;
      f.curve.forEach((q, i) => { if (Math.abs(q[1] - (LINE_X[0] + LINE_X[1] * q[0])) > Math.abs(f.curve[k][1] - (LINE_X[0] + LINE_X[1] * f.curve[k][0]))) k = i; });
      ancFn('fence2', () => at(STEP, f.curve[k][0], 6, FB + KD * lerp(f.curve[k][1], LINE_X[0] + LINE_X[1] * f.curve[k][0], S.subT)));
    }

    // ---------- 7. RANSAC: design places with their 0.5 nm circles, the SEM centres, the affine as a grid ----------
    // A hole's design place is the middle of a circle of radius τ = 0.5 nm (at this plate's scale). Its SEM
    // centre is a dot, off the middle by its SEM − design less the model being tried, with a tail back to the
    // middle. A dot inside its circle agrees with the model.
    const tauMat = basic('ransac', 7, { color: 0x6cc8ff, transparent: true, opacity: 0.85, depthWrite: false });
    const tau7 = inst(ringGeo(TAU * K7 - 0.011, TAU * K7), tauMat, CON.length);
    CON.forEach((c) => putInst(tau7, c.k, c.X, LVY(7) + TOP + 0.004, -c.Y, 1));
    const pts7 = inst(discGeo(0.03, 14), basic('ransac', 7), CON.length);
    const tailMat = lineMat('ransac', 7, 0xffb46e, 0.75);
    const tail7 = liveLine(CON.length * 2, tailMat, true);
    const pos7 = new Float32Array(CON.length * 2);   // where each dot is this frame (X, Y)
    CON.forEach((c) => { pos7[c.k * 2] = c.X; pos7[c.k * 2 + 1] = c.Y; });
    const GX = [];
    for (let x = -3; x <= 3.001; x += 0.6) GX.push(x);
    const GY = [];
    for (let y = -3.9; y <= 3.901; y += 0.6) GY.push(y);
    const gridMat = lineMat('ransac', 7, 0x8fd3ff, 0.55);
    const grid = liveLine((GX.length + GY.length) * 2, gridMat, true);
    const triMat = lineMat('ransac', 7, 0xffd36e, 1);
    const triLine = liveLine(3, triMat, false, true);
    const triRingMat = basic('ransac', 7, { color: 0xffd36e, transparent: true, depthWrite: false });
    const triRings = inst(ringGeo(0.055, 0.075), triRingMat, 3);
    // B's dot (red ring) and A's (gold), where the tour names them
    const bRingMat = basic('ransac', 7, { color: 0xff6b6b, transparent: true, depthWrite: false });
    const bRing = new T.Mesh(ringGeo(0.06, 0.08), bRingMat);
    scene.add(bRing);
    ancFn('raB', () => at(pos7[IB * 2] + 0.08, pos7[IB * 2 + 1], 7, 0.01));
    anc('raNE', at(MOS.x1 - 0.6, MOS.y1, 7, 0.01));
    ancFn('tri', () => {
      const tri = S.degK > 0 ? DEGEN : ITERS[clamp(S.iter, 0, ITERS.length - 1)].tri;
      const c = tri.map((k) => CON[k]);
      // the corner furthest east, where the note beside the plate is nearest
      const e = c.reduce((b, q) => (q.X > b.X ? q : b), c[0]);
      return at(e.X + 0.08, e.Y, 7, 0.01);
    });
    // MaskReg's moving window: a band across the stripes (or one per stripe) that moves along y
    const winMat = glow('ransac', 7, 0x8fd3ff, 0.16);
    const winEdgeMat = lineMat('ransac', 7, 0x8fd3ff, 0.9);
    const wins = [0, 1, 2].map(() => {
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(1, 1)), winMat);
      scene.add(m);
      const e = liveLine(4, winEdgeMat, false, true);
      return { m: m, e: e };
    });
    ancFn('winE', () => at(MOS.x1, S.winY, 7, 0.01));

    // ---------- 8. the report ----------
    const heatGeo = flatGeo(new T.PlaneGeometry(PITCH * 0.92, PITCH * 0.92));
    const heat = inst(heatGeo, basic('report', 8), CON.length);
    CON.forEach((c) => putInst(heat, c.k, c.X, LVY(8) + TOP + 0.003, -c.Y, 1));
    const arr8 = arrowSet(CON.length, basic('report', 8), 0.012, 0.05);
    const dot8 = inst(discGeo(0.022, 12), basic('report', 8, { color: 0xc7ccd6 }), CON.length);
    CON.forEach((c) => putInst(dot8, c.k, c.X, LVY(8) + TOP + 0.006, -c.Y, 1));
    // the grid average: squares of several pitches, each one colour
    const CELL = 0.9;
    const cells = [];
    for (let y = MOS.y0; y < MOS.y1 - 0.01; y += CELL) {
      for (let x = MOS.x0; x < MOS.x1 - 0.01; x += CELL) {
        const ks = CON.filter((c) => c.X >= x && c.X < x + CELL && c.Y >= y && c.Y < y + CELL).map((c) => c.k);
        if (ks.length) cells.push({ x: x + CELL / 2, y: y + CELL / 2, v: ks.reduce((s, k) => s + RES[k][0], 0) / ks.length });
      }
    }
    const cellMesh = inst(flatGeo(new T.PlaneGeometry(CELL * 0.96, CELL * 0.96)), basic('report', 8), cells.length);
    cells.forEach((c, i) => putInst(cellMesh, i, c.x, LVY(8) + TOP + 0.005, -c.y, 1));
    // side profiles: the row means on a board along the east edge, the column means along the south edge
    const WALL_H = 1.3;
    const boardMat = glow('report', 8, 0x8fd3ff, 0.06);
    const rowBoard = new T.Mesh(new T.PlaneGeometry(MOS.y1 - MOS.y0 + 0.3, WALL_H), boardMat);
    rowBoard.rotation.y = Math.PI / 2;
    rowBoard.position.set(MOS.x1 + 0.45, LVY(8) + TOP + WALL_H / 2, 0);
    scene.add(rowBoard);
    const colBoard = new T.Mesh(new T.PlaneGeometry(MOS.x1 - MOS.x0 + 0.3, WALL_H), boardMat);
    colBoard.position.set(0, LVY(8) + TOP + WALL_H / 2, -MOS.y0 + 0.45);
    scene.add(colBoard);
    const profMat = lineMat('report', 8, 0xffd36e, 1);
    const zeroMat = lineMat('report', 8, 0x6b7586, 0.9);
    const rowProf = staticLine(ROWS.map((Y, i) => V(MOS.x1 + 0.45, LVY(8) + TOP + WALL_H / 2 + KW * ROW_MEAN[i], -Y)), profMat);
    const colProf = staticLine(COLS.map((X, i) => V(X, LVY(8) + TOP + WALL_H / 2 + KW * COL_MEAN[i], -MOS.y0 + 0.45)), profMat);
    const rowZero = staticLine([V(MOS.x1 + 0.45, LVY(8) + TOP + WALL_H / 2, -MOS.y0), V(MOS.x1 + 0.45, LVY(8) + TOP + WALL_H / 2, -MOS.y1)], zeroMat);
    const colZero = staticLine([V(MOS.x0, LVY(8) + TOP + WALL_H / 2, -MOS.y0 + 0.45), V(MOS.x1, LVY(8) + TOP + WALL_H / 2, -MOS.y0 + 0.45)], zeroMat);
    const walls = [rowBoard, colBoard, rowProf, colProf, rowZero, colZero];
    anc('rowWall', V(MOS.x1 + 0.45, LVY(8) + TOP + WALL_H, -1.5));
    anc('colWall', V(1.2, LVY(8) + TOP, -MOS.y0 + 0.45));
    const mark8 = markOn(8, 'report');
    anc('reA', at(AX + 0.11, AY, 8, 0.01));
    anc('reNE', at(MOS.x1 - 1.0, MOS.y1, 8, 0.01));
    // the tip of B's arrow, and B's design place
    anc('reB', at(BX + KR * RES[IB][0], BY + KR * RES[IB][1], 8, 0.01));
    anc('reB0', at(BX - 0.11, BY, 8, 0.01));

    // ---------- the lanes of contact A (gold) and contact B (red) up the stack ----------
    // A is in two images, so its lane forks on the images' plate; B is in one.
    const laneMat = dashMat('laneA', -1, 0xffd36e, 0.9, 0.09);
    const lanePts = [at(AX, AY, 0, 0.02), at(A1[0], A1[1], 1, 0.02), at(AX, AY, 0, 0.02), at(A1b[0], A1b[1], 1, 0.02),
      at(A1[0], A1[1], 1, 0.02), at(AX, AY, 2, 0.02), at(A1b[0], A1b[1], 1, 0.02), at(AX, AY, 2, 0.02),
      at(AX, AY, 2, 0.02), at(AX, AY, 8, 0.6)];
    const lane = new T.LineSegments(new T.BufferGeometry().setFromPoints(lanePts), laneMat);
    lane.computeLineDistances();
    scene.add(lane);
    const laneRingMat = basic('laneA', -1, { color: 0xffd36e, transparent: true, depthWrite: false });
    const laneRingPos = [[AX, AY, 0], [A1[0], A1[1], 1], [A1b[0], A1b[1], 1]].concat([2, 3, 4, 5, 6, 7, 8].map((k) => [AX, AY, k]));
    const laneRings = inst(ringGeo(0.1, 0.13), laneRingMat, laneRingPos.length);
    laneRingPos.forEach((p, i) => putInst(laneRings, i, p[0], LVY(p[2]) + TOP + 0.02, -p[1], 1));
    const laneBMat = dashMat('laneA', -1, 0xff6b6b, 0.9, 0.09);
    const laneBPts = [at(BX, BY, 0, 0.02), at(B1[0], B1[1], 1, 0.02), at(B1[0], B1[1], 1, 0.02), at(BX, BY, 2, 0.02),
      at(BX, BY, 2, 0.02), at(BX, BY, 8, 0.6)];
    const laneB = new T.LineSegments(new T.BufferGeometry().setFromPoints(laneBPts), laneBMat);
    laneB.computeLineDistances();
    scene.add(laneB);
    const laneBRingMat = basic('laneA', -1, { color: 0xff6b6b, transparent: true, depthWrite: false });
    const laneBRingPos = [[BX, BY, 0], [B1[0], B1[1], 1]].concat([2, 3, 4, 5, 6, 7, 8].map((k) => [BX, BY, k]));
    const laneBRings = inst(ringGeo(0.1, 0.13), laneBRingMat, laneBRingPos.length);
    laneBRingPos.forEach((p, i) => putInst(laneBRings, i, p[0], LVY(p[2]) + TOP + 0.02, -p[1], 1));
    anc('laneA0', at(AX + 0.13, AY, 0, 0.02));
    anc('laneB0', at(BX - 0.13, BY, 0, 0.02));
    anc('laneA8', at(AX + 0.13, AY, 8, 0.6));
    anc('laneB8', at(BX - 0.13, BY, 8, 0.6));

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
    PLACES.forEach((p, k) => proxy(p, 0, LVY(k) + (k === 6 || k === 8 ? 0.6 : 0.15), PW, k === 6 || k === 8 ? 1.5 : 0.5, PD, 0, () => lvF[k] > 0.3));
    const hlBox = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(1, 1, 1)), new T.LineBasicMaterial({ color: 0xd6d0ff, transparent: true, opacity: 0.5, depthTest: false }));
    hlBox.visible = false;
    hlBox.renderOrder = 10;
    scene.add(hlBox);
