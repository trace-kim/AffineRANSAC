  // =====================================================================
  // 3D scene: the steps of the measurement as a stack of plates, from the photomask at the bottom to the
  // registration error at the top. A plate is a step (what has to be done); the methods a step can use are
  // drawn on that step's plate. Every plate shows the same patch of the mask (the twelve images of the
  // running example), as far as the data has been processed at that step, so that a hole sits at the same
  // place on every plate and contact A can be followed up the stack. Every frame the beat's director fills
  // S, apply() writes S into the meshes, and the close-ups read the same S.
  // Design (X, Y) lies flat on a plate: x = X, z = −Y. Errors are nm, drawn many times larger than they
  // are (each plate has its own factor).
  // This part: the set-up, the plates, the mask and the SEM images. 31-scene.js: the plates above them.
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
      time: 0, ct: 0, st: 0, lt: 0, dir: null, ph: 0, emph: null, view: null, focus: false, sel: null, spot: null,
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
    // One plate per step, in the order the data passes them.
    const PLACES = ['mask', 'tiles', 'nominal', 'stitched', 'design', 'pairs', 'calib', 'report'];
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
    const K7 = 0.15;                      // calibration: SEM − design, large enough for RANSAC's 0.5 nm circles
    const KR = 0.3;                       // report: what the calibration leaves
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
    // Groups kept bright in each beat: a level's contents (named by its place) and its plate (p0 … p7).
    // Plates above the subject's level vanish (S.cap), so that the camera looks down on the subject.
    const EMPH = {
      mask: ['mask', 'p0', 'beam'],
      tiles: ['tiles', 'p1'],
      nominal: ['nominal', 'p2'],
      place: ['nominal', 'p2', 'tiles', 'p1'],
      stitched: ['stitched', 'p3'],
      design: ['design', 'p4'],
      pairs: ['pairs', 'p5'],
      calib: ['calib', 'p6'],
      report: ['report', 'p7'],
      flowA: ['laneA', 'mask', 'tiles', 'nominal', 'stitched', 'design', 'pairs', 'calib', 'report', 'p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7'],
      recapLow: ['mask', 'tiles', 'p0', 'p1'],
      recapMid: ['nominal', 'stitched', 'p2', 'p3'],
      recapHigh: ['design', 'pairs', 'p4', 'p5'],
      recapTop: ['calib', 'report', 'p6', 'p7']
    };
    const DIM = 0.1;
    const DIMG = { p0: 0.45, p1: 0.45, p2: 0.45, p3: 0.45, p4: 0.45, p5: 0.45, p6: 0.45, p7: 0.45, beam: 0, laneA: 0 };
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
    // segments (pairs of points) that never change
    const staticSegs = (pts, mat, parent) => {
      const ln = new T.LineSegments(new T.BufferGeometry().setFromPoints(pts), mat);
      if (mat.isLineDashedMaterial) ln.computeLineDistances();
      (parent || scene).add(ln);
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
      // the far east corner: the point of a plate furthest right when the stack is seen from the front-right
      anc('L' + k + 'n', V(PW / 2, LVY(k), -PD / 2));
    }
    // The levels' own anchors: the east edge of what a plate shows (the twelve images; on the images' plate they
    // are spread out), where the note meets a whole plate.
    ['maskE', 'tilesE', 'nomE', 'stE', 'desE', 'parE', 'caE', 'reE'].forEach((key, k) => anc(key, V(k === 1 ? SPR + TS / 2 : MOS.x1, LVY(k) + TOP, 0)));
    anc('towerE', V(PW / 2, LVY(3.5), 0));
    // the two halves of the work, named at the front-left corners of the plates in the middle of each half
    anc('half1', V(-PW / 2, LVY(1.5), PD / 2));
    anc('half2', V(-PW / 2, LVY(5.5), PD / 2));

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
    anc('maskBe', at(BX + B_OFF[0] + CR, BY + B_OFF[1], 0, 0.004));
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
    // the images' far east corner: beside the note when the mask is seen from the front-right
    anc('maskNE', at(MOS.x1, MOS.y1 - 0.6, 0, 0.02));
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
    // a hole without a bright rim (as in the images that have none): dark inside, grey outside
    const flatVal = (d) => 52 + 72 / (1 + Math.exp(-(d - CR) / 0.006));
    const BAND_LV = 150;    // the brightness that divides the bright band from the background
    const DARK_LV = 88;     // and the one that divides a hole from the background where there is no band
    const RB = CR - 0.008;  // band detection: the region a band encloses ends at the band's inner side
    const RE = CR - 0.01;   // the refined edge: where the brightness passes the middle of hole and band
    const paint = (fn) => canvasTex(NPX, NPX, (ctx, w, h) => {
      const img = ctx.createImageData(w, h);
      for (let py = 0; py < h; py++) {
        for (let px = 0; px < w; px++) {
          const c = fn(px, py);
          const i4 = (py * w + px) * 4;
          img.data[i4] = c[0];
          img.data[i4 + 1] = c[1];
          img.data[i4 + 2] = c[2];
          img.data[i4 + 3] = c[3];
        }
      }
      ctx.putImageData(img, 0, 0);
    });
    const greyPx = (v) => { const c = clamp(Math.round(v), 0, 255); return [c, c, Math.min(255, c + 6), 255]; };
    const noiseAt = (px, py, i) => (hash(px, py, i) + hash(py, px, i + 7) - 1) * 46;
    const PX_ON = [214, 208, 255, 255];
    const PX_OFF = [18, 21, 28, 255];
    const PX_BAND = [242, 194, 101, 255];
    // an image of the hole grid, or what a detection makes of it:
    //   raw / clean / noisy: the image with its noise, denoised, and with far more noise;
    //   noband / ramp: holes without a bright rim, on an even background and on one that brightens to the right;
    //   band / noisyBand: the pixels brighter than the band's level (of the image, and of the noisy one);
    //   region: the regions the bands enclose (clear elsewhere); nbMask / rampMask: the pixels darker than the
    //   one threshold, without and with the brightening background.
    const paintTile = (t, mode) => paint((px, py) => {
      const X = t.X - TS / 2 + (px + 0.5) * PXU;
      const Y = t.Y + TS / 2 - (py + 0.5) * PXU;
      const d = Math.hypot(X - (0.1 + PITCH * Math.round((X - 0.1) / PITCH)), Y - (0.1 + PITCH * Math.round((Y - 0.1) / PITCH)));
      const n = noiseAt(px, py, t.i);
      const ramp = 130 * (px / NPX - 0.5);
      if (mode === 'clean') return greyPx(semVal(d) + n * 0.12);
      if (mode === 'noisy') return greyPx(semVal(d) + n * 2.1);
      if (mode === 'noband') return greyPx(flatVal(d) + n * 0.45);
      if (mode === 'ramp') return greyPx(flatVal(d) + ramp + n * 0.45);
      if (mode === 'band') return semVal(d) > BAND_LV ? PX_BAND : PX_OFF;
      if (mode === 'noisyBand') return semVal(d) + n * 1.7 > BAND_LV ? PX_BAND : PX_OFF;
      if (mode === 'region') return d < RB ? [214, 208, 255, 235] : [0, 0, 0, 0];
      if (mode === 'nbMask') return flatVal(d) < DARK_LV ? PX_ON : PX_OFF;
      if (mode === 'rampMask') return flatVal(d) + ramp < DARK_LV ? PX_ON : PX_OFF;
      return greyPx(semVal(d) + n);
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
    // Pictures laid over image 6, each faded in by the beat that needs it. They are drawn in this order (a
    // later one over an earlier one) and before everything else that is see-through, so that outlines and
    // marks stay on top of them.
    let overN = 0;
    const overT5 = (tex, parent) => {
      const mat = basic('tiles', 1, { map: pixelated(tex), transparent: true, opacity: 1, depthWrite: false });
      const m = new T.Mesh(flatGeo(new T.PlaneGeometry(TS, TS)), mat);
      m.position.copy(at(s5[0], s5[1], 1, 0.005 + overN * 0.0004));
      m.renderOrder = -30 + overN;
      overN++;
      (parent || scene).add(m);
      return { m: m, mat: mat };
    };
    const OVER = {};
    ['noband', 'ramp', 'noisy', 'clean', 'band', 'noisyBand', 'nbMask', 'rampMask', 'region'].forEach((mode) => { OVER[mode] = overT5(paintTile(T5, mode)).mat; });
    anc('t6E', V(s5[0] + TS / 2, LVY(1) + TOP, -s5[1]));
    anc('t6N', V(s5[0], LVY(1) + TOP, -s5[1] - TS / 2));
    // a whole hole at the east edge of image 6, level with its middle: where the words about the band point
    const H6 = T5.obs.map((k) => CON[OBS[k].c]).reduce((b, c) => (c.X > b.X || (c.X === b.X && Math.abs(c.Y - T5.Y) < Math.abs(b.Y - T5.Y)) ? c : b));
    const h6 = onTile(T5, H6.X, H6.Y);
    anc('h6band', V(h6[0] + CR + 0.014, LVY(1) + TOP + 0.01, -h6[1]));
    // holes image 6 cuts at its edges, ringed where they are dropped
    const cutMat = basic('tiles', 1, { color: 0xff6b6b, transparent: true, depthWrite: false });
    const cutRing = inst(ringGeo(CR + 0.012, CR + 0.03), cutMat, CUT[5].length);
    CUT[5].forEach((p, i) => {
      const q = onTile(T5, p[0], p[1]);
      putInst(cutRing, i, q[0], LVY(1) + TOP + 0.012, -q[1], 1);
    });
    // one of them, on the image's bottom edge a few holes in from its east corner: where the words about them
    // point (this image cuts holes at its left and bottom edges)
    const cutLow = CUT[5].filter((p) => p[1] === Math.min(...CUT[5].map((q) => q[1]))).sort((a, b) => b[0] - a[0]);
    const cutQ = onTile(T5, cutLow[Math.min(2, cutLow.length - 1)][0], cutLow[0][1]);
    anc('cut6', V(cutQ[0], LVY(1) + TOP, -cutQ[1] + CR + 0.03));
    // the centres found, on every image
    const dotGeo = discGeo(0.026, 14);
    const dotMat = basic('tiles', 1, { color: 0x7fe0b0 });
    const dots1 = inst(dotGeo, dotMat, OBS.length);

    // Contact A in image 6, up close. The detection's outline follows the pixels (a staircase); the edge is
    // then looked for again along the normal of every outline point, and the points found make the contour.
    const yA = LVY(1) + TOP;
    const stairPts = (r, n) => {
      // the boundary of the pixels (of size PXU / n) whose centres lie within radius r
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
      return pts.map((p) => V(A1[0] + p[0], yA + 0.012, -A1[1] + p[1]));
    };
    const stairMat = lineMat('tiles', 1, 0xffb46e, 1);
    const stair = staticLine(stairPts(RB, 1), stairMat, true);
    const fineMat = lineMat('tiles', 1, 0xffb46e, 1);
    const stairFine = staticLine(stairPts(RB, 4), fineMat, true);
    // the outline of the dark pixels where the hole has no bright rim
    const stairNBMat = lineMat('tiles', 1, 0xffb46e, 1);
    const stairNB = staticLine(stairPts(CR, 1), stairNBMat, true);
    const smoothMat = lineMat('tiles', 1, 0x7fe0b0, 1);
    const smooth = staticLine(Array.from({ length: 64 }, (_, i) => V(A1[0] + RE * Math.cos(i * Math.PI / 32), yA + 0.014, -A1[1] + RE * Math.sin(i * Math.PI / 32))), smoothMat, true);
    // the normals, drawn one after the other (apply() sets how many)
    const NN = 32;
    const nAng = (i) => i * 2 * Math.PI / NN;
    const NR0 = RB - 0.03;
    const NR1 = RB + 0.03;
    const nrmAt = (i, r) => V(A1[0] + r * Math.cos(nAng(i)), yA + 0.013, -A1[1] - r * Math.sin(nAng(i)));
    const normMat = lineMat('tiles', 1, 0xf2f4f8, 0.8);
    const normPts = [];
    for (let i = 0; i < NN; i++) normPts.push(nrmAt(i, NR0), nrmAt(i, NR1));
    const norms = new T.LineSegments(new T.BufferGeometry().setFromPoints(normPts), normMat);
    scene.add(norms);
    // the normal the close-up reads, drawn brighter, and the place on it where the brightness is being read
    const hotNormMat = lineMat('tiles', 1, 0xffd36e, 1);
    const hotNorm = liveLine(2, hotNormMat, false);
    const probeMat = basic('tiles', 1, { color: 0xffd36e, transparent: true, depthWrite: false });
    const probe = new T.Mesh(discGeo(0.0032, 14), probeMat);
    scene.add(probe);
    // the edge found on each normal, and the contour through those points
    const edgeDotMat = basic('tiles', 1, { color: 0x7fe0b0 });
    const edgeDots = inst(discGeo(0.0036, 12), edgeDotMat, NN);
    const edgeLineMat = lineMat('tiles', 1, 0x7fe0b0, 1);
    const edgeLine = liveLine(NN, edgeLineMat, false, true);
    // scatter of the points along their normals (fixed), a point that jumps out alone, a bump several points share
    const EJ = Array.from({ length: NN }, (_, i) => hash(i, 3, 1) * 2 - 1);
    const SPIKE_I = 5;
    const bumpOf = (i) => Math.exp(-Math.pow((i - 21) / 1.7, 2));
    const crossMat = basic('tiles', 1, { color: 0x7fe0b0 });
    const cross = new T.Group();
    [0, 1].forEach((k) => {
      const b = new T.Mesh(flatGeo(new T.PlaneGeometry(k ? 0.0035 : 0.03, k ? 0.03 : 0.0035)), crossMat);
      cross.add(b);
    });
    cross.position.copy(at(A1[0], A1[1], 1, 0.016));
    scene.add(cross);
    anc('zoomC', V(A1[0] + CR + 0.012, yA + 0.014, -A1[1]));
    anc('zoomN', V(A1[0], yA + 0.014, -A1[1] - CR - 0.014));
    ancFn('probe', () => nrmAt(S.probeI, lerp(NR0, NR1, S.probeT)));
    anc('spike', nrmAt(SPIKE_I, RE + 0.03));
    anc('bump', nrmAt(21, RE + 0.014));

    // ---------- 1b. a pattern that is not a contact hole (the contours of any pattern) ----------
    // Bright lines on dark spaces with an elbow, a line that ends and two islands, drawn over image 6 (A) and
    // the image above it (B), so that the two share an overlap. Coordinates here are scene units from the middle
    // of image 6, y up; every shape is a polygon, counter-clockwise, so that its outward side is known.
    const rectP = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    const SHAPES = [
      rectP(-0.94, -3, -0.78, 4), rectP(-0.54, -3, -0.38, 4), rectP(-0.14, -3, 0.02, 4),   // lines through both images
      rectP(0.26, 0.15, 0.42, 4),                                                          // a line that ends in A
      rectP(1.04, -3, 1.2, 4),                                                             // a line the right edge cuts
      [[0.2, -0.75], [0.85, -0.75], [0.85, -0.25], [0.69, -0.25], [0.69, -0.59], [0.2, -0.59]],   // an elbow
      rectP(0.6, 0.8, 0.9, 0.96),                                                          // an island in the overlap
      rectP(0.58, 1.9, 0.9, 2.3)                                                           // and one in B only
    ];
    const inPoly = (P, x, y) => {
      let c = false;
      for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
        if ((P[i][1] > y) !== (P[j][1] > y) && x < (P[j][0] - P[i][0]) * (y - P[i][1]) / (P[j][1] - P[i][1]) + P[i][0]) c = !c;
      }
      return c;
    };
    const segDist = (a, b, x, y) => {
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const t = clamp(((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy), 0, 1);
      return Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy);
    };
    const patVal = (x, y) => {
      let inside = false;
      let d = 9;
      SHAPES.forEach((P) => {
        if (inPoly(P, x, y)) inside = true;
        P.forEach((a, i) => { d = Math.min(d, segDist(a, P[(i + 1) % P.length], x, y)); });
      });
      return (inside ? 150 : 56) + 88 * Math.exp(-Math.pow(d / 0.013, 2));
    };
    const BY0 = STEP;   // B's middle, above A's
    const paintPat = (oy, seed) => paint((px, py) => greyPx(patVal(-TS / 2 + (px + 0.5) * PXU, oy + TS / 2 - (py + 0.5) * PXU) + noiseAt(px, py, seed) * 0.7));
    // The contours of one image: every polygon edge inside the image; an edge along the image's border is no edge.
    // closed: the shape lies wholly inside the image; open: the image cuts it. ticks: the side each edge faces.
    const contoursOf = (oy) => {
      const lim = TS / 2 - 1e-6;
      const out = { closed: [], open: [], ticks: [] };
      SHAPES.forEach((P) => {
        const whole = P.every((q) => Math.abs(q[0]) < lim && Math.abs(q[1] - oy) < lim);
        P.forEach((a, i) => {
          const b = P[(i + 1) % P.length];
          const vert = a[0] === b[0];
          // the part of the edge inside the image
          const fix = vert ? a[0] : a[1] - oy;
          if (Math.abs(fix) >= lim) return;
          const lo = Math.max(-lim, Math.min(vert ? a[1] - oy : a[0], vert ? b[1] - oy : b[0]));
          const hi = Math.min(lim, Math.max(vert ? a[1] - oy : a[0], vert ? b[1] - oy : b[0]));
          if (hi <= lo) return;
          const p0 = vert ? [a[0], lo + oy] : [lo, a[1]];
          const p1 = vert ? [a[0], hi + oy] : [hi, a[1]];
          (whole ? out.closed : out.open).push(p0, p1);
          // outward: the edge direction turned clockwise
          const len0 = Math.hypot(b[0] - a[0], b[1] - a[1]);
          const nx = (b[1] - a[1]) / len0;
          const ny = -(b[0] - a[0]) / len0;
          const n = Math.max(1, Math.round((hi - lo) / 0.16));
          for (let k = 0; k < n; k++) {
            const f = (k + 0.5) / n;
            const q = [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f];
            out.ticks.push(q, [q[0] + nx * 0.045, q[1] + ny * 0.045]);
          }
        });
      });
      return out;
    };
    // pattern coordinates on the images' plate (A sits where image 6 does)
    const patV = (p, h) => V(s5[0] + p[0], yA + h, -(s5[1] + p[1]));
    const patA = overT5(paintPat(0, 31));
    const cA = contoursOf(0);
    const cB = contoursOf(BY0);
    const contClosedMat = lineMat('tiles', 1, 0xd6d0ff, 1);
    const contOpenMat = lineMat('tiles', 1, 0xffd36e, 1);
    const contTickMat = lineMat('tiles', 1, 0xf2f4f8, 0.9);
    staticSegs(cA.closed.map((p) => patV(p, 0.013)), contClosedMat);
    staticSegs(cA.open.map((p) => patV(p, 0.013)), contOpenMat);
    staticSegs(cA.ticks.map((p) => patV(p, 0.0135)), contTickMat);
    // B: its picture and its contours move together (it slides in from its place on this plate to where it
    // overlaps A, a little off, and is then shifted until its contours meet A's)
    const patBGroup = new T.Group();
    scene.add(patBGroup);
    const patB = overT5(paintPat(BY0, 47), patBGroup);
    patB.m.position.copy(at(s5[0], s5[1] + BY0, 1, 0.0092));
    const contBMat = lineMat('tiles', 1, 0xff9bcb, 1);
    staticSegs(cB.closed.concat(cB.open).map((p) => patV(p, 0.0145)), contBMat, patBGroup);
    // where the two images' contours are compared: short links across the gap between A's and B's line edges
    const linkMat = lineMat('tiles', 1, 0xffffff, 0.95);
    const PAT_OFF = [0.085, 0.05];   // how far B lies off where it should (its stage error, drawn large)
    const patLinks = liveLine(40, linkMat, true);
    const LINK_AT = [];
    [-0.94, -0.78, -0.54, -0.38, -0.14, 0.02, 0.26, 0.42].forEach((x) => [0.78, 0.92, 1.04].forEach((y) => { if (LINK_AT.length < 20) LINK_AT.push([x, y]); }));
    anc('patE', patV([TS / 2, 0], 0.013));
    anc('patClosed', patV([0.85, -0.5], 0.013));
    anc('patOpen', patV([-0.38, -0.2], 0.013));
    anc('patOv', patV([TS / 2, 0.9], 0.013));
    anc('patS', patV([0, -TS / 2], 0.013));
    // in the close view of the left of the overlap: its east end and its top
    anc('patOvE', patV([0.52, 0.9], 0.013));
    anc('patOvN', patV([-0.3, TS / 2], 0.013));
    ancFn('patBN', () => patV([0, BY0 + TS / 2], 0.013).add(patBGroup.position));

    // ---------- 1c. horizontal lines and spaces: the heights between the white bands, in ten slices ----------
    // Lines and spaces look alike in tone; the white bands between them are what the image shows. (MaskReg's
    // temporary method for this pattern.)
    const HP = 0.25;   // the bands' period
    const hlsEdge = (y) => { const u = (y + 0.07) / HP; return Math.abs(u - Math.round(u)) * HP; };
    const hlsOver = overT5(paint((px, py) => {
      const y = TS / 2 - (py + 0.5) * PXU;
      const band = Math.floor((y + 0.07) / HP);
      return greyPx((band % 2 ? 104 : 92) + 125 * Math.exp(-Math.pow(hlsEdge(y) / 0.011, 2)) + noiseAt(px, py, 59) * 0.6);
    }));
    const hlsCutMat = dashMat('tiles', 1, 0xf2f4f8, 0.75, 0.05);
    const hlsCuts = [];
    for (let i = 1; i < 10; i++) hlsCuts.push(patV([-TS / 2 + i * TS / 10, -TS / 2], 0.013), patV([-TS / 2 + i * TS / 10, TS / 2], 0.013));
    staticSegs(hlsCuts, hlsCutMat);
    // the centre of every whole band in every slice, slice by slice from the left (a band the image's top or
    // bottom cuts gives none)
    const hlsPts = [];
    for (let i = 0; i < 10; i++) {
      for (let b = -6; b <= 6; b++) {
        const y0 = b * HP - 0.07;
        if (y0 >= -TS / 2 + 0.01 && y0 + HP <= TS / 2 - 0.01) hlsPts.push([-TS / 2 + (i + 0.5) * TS / 10, y0 + HP / 2]);
      }
    }
    const hlsDotMat = basic('tiles', 1, { color: 0x7fe0b0, transparent: true, depthWrite: false });
    const hlsDots = inst(discGeo(0.02, 12), hlsDotMat, hlsPts.length);
    anc('hlsE', patV([TS / 2, 0.06], 0.013));
    anc('hlsCut', patV([-TS / 2 + 3 * TS / 10, TS / 2], 0.013));
