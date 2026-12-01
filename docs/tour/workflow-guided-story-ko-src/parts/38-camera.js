    // ---------- camera rig ----------
    const camS = { target: V(0, LVY(3.5), 0), theta: 0.55, phi: 0.36, r: 35 };
    const tween = { active: false, t: 0, dur: 1, from: null, to: null };
    const aspect = () => g.vw / Math.max(1, g.vh);
    // The intro backs off on narrow screens, where its model sits in the strip of room under the intro card.
    const homeK = () => Math.max(1, 1.45 / Math.max(0.4, aspect()));
    const homeView = () => {
      const v = VIEWS.all;
      const hv = { target: v[0].clone(), theta: v[1], phi: v[2], r: 35 * homeK() };
      // the intro and 자유 탐색: the whole model fitted into the room no panel covers (g.room, from the
      // story), with a margin for the markers' circles at its edges
      if (g.room) {
        const rw = Math.max(150, g.room.r - g.room.l - 24);
        const rh = Math.max(150, g.room.b - g.room.t - 28);
        hv.r = Math.max(v[3] * g.vh / (UNIT * rw), v[4] * g.vh / (UNIT * rh)) * 1.08;
      }
      return hv;
    };
    const shift = { x: 0, y: 0, tx: 0, ty: 0 };
    // A slight sway about the beat's view shows the model's depth: SWAY rad to each side of the view, one turn
    // in 2π / SWAY_W seconds, starting from the view itself when a flight ends. It is kept this small because
    // the note stands against its subject: a wider sway (0.12 rad, and up to twice that to one side) slid the
    // subject under the note, or away from it, while the beat was being read.
    const SWAY = 0.03;
    const SWAY_W = 0.25;
    let swayT = 0;
    const flyCam = (tgt, th2, ph, r, dur) => {
      let dth = th2 - camS.theta;
      dth = ((((dth + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
      swayT = 0;
      tween.active = true;
      tween.t = 0;
      tween.dur = g.calm ? 0.01 : (dur || 1.1);
      tween.from = { target: camS.target.clone(), theta: camS.theta, phi: camS.phi, r: camS.r };
      tween.to = { target: tgt.clone(), theta: camS.theta + dth, phi: ph, r: r };
    };
    // Beat views [target, theta, phi, width, height, dock] (theta from +z toward +x); a beat names its
    // view. width and height are how many scene units the subject spans, centred on target, kept tight
    // so that the note beside the subject stands close to the part it is about. dock is the side of the
    // subject where the note sits: the story reserves that side of the free screen, and flySpot pulls
    // back until the subject fits the rest. A plate is seen from above at a slant; the plates above it
    // have faded out (S.cap), so nothing stands between the camera and it.
    // A plate's view frames the twelve images, not the whole plate, and is turned only a little: the east edge of
    // the images then stands upright on the screen (the turn makes up for the near edge looking wider), so the
    // note beside it is close to the picture all along that edge. The box's middle is where the images' outline
    // falls on the screen, a little west and toward the camera of the plate's middle.
    const TH = 0.08;
    const plateV = (k) => [V(-0.3, LVY(k) + TOP, 0.35), TH, 0.95, 6.6, 7.1, 'e'];
    // Contact A up close on plate k: A stands dx west of the box's east edge side, so that the note is beside it
    // and its neighbours show to its west.
    const zoomV = (k, w, dx) => [V(AX - dx, LVY(k) + TOP, -AY + 0.02), TH, 1.0, w, w * 0.9, 'e'];
    const VIEWS = {
      all: [V(0, LVY(3.5), 0), 0.55, 0.36, 12.6, 19.6, 'e'],
      // the mask from above, without the SEM's column
      maskTop: [V(-0.3, LVY(0) + TOP, 0.35), TH, 0.95, 6.6, 7.3, 'e'],
      // contact B on the mask with its neighbours to the west: the hole as made against its design outline
      maskB: [V(BX - 0.17, LVY(0) + TOP, -BY), TH, 1.0, 0.62, 0.54, 'e'],
      // the mask with the SEM's column above it
      mask: [V(0.1, LVY(0) + 1.1, 0), 0.4, 0.68, 8.8, 8.6, 'e'],
      tile: [V(s5[0], LVY(1) + TOP, -s5[1]), TH, 1.02, 2.4, 2.3, 'e'],
      contact: [V(A1[0], LVY(1) + TOP, -A1[1]), TH, 1.05, 0.185, 0.2, 'e'],
      // all twelve images, spread out on their plate
      tiles: [V(-0.3, LVY(1) + TOP, 0.4), TH, 0.95, 8.0, 9.5, 'e'],
      // the pattern that is not a contact: image 6 with the image above it, and the left of their overlap
      patPair: [V(s5[0], LVY(1) + TOP, -(s5[1] + 1.2)), TH, 1.02, 2.5, 4.7, 'e'],
      patOv: [V(s5[0] - 0.3, LVY(1) + TOP, -(s5[1] + 0.9)), TH, 1.05, 1.8, 0.9, 'e'],
      // the images coming together from the spread they had on their own plate
      place: [V(-0.3, LVY(2) + TOP, 0.4), TH, 0.95, 8.0, 9.5, 'e'],
      nominal: plateV(2),
      // contact A in the overlap of images 6 and 11, and the whole of that overlap
      ovZoom: zoomV(2, 0.8, 0.28),
      ovStrip: [V(0.9, LVY(2) + TOP, -0.9), TH, 1.0, 0.75, 2.4, 'e'],
      stitched: plateV(3),
      stZoom: zoomV(3, 0.8, 0.29),
      // image 6 with the edge of the image beside it and of the one below it
      stTug: [V(-0.25, LVY(3) + TOP, -0.6), TH, 1.0, 3.0, 3.2, 'e'],
      // the place at the plate's east side where the twelve images are laid on top of each other
      stackV: [V(STACK_X - 0.55, LVY(3) + TOP, 0), TH, 1.0, 3.6, 3.4, 'e'],
      design: plateV(4),
      desZoom: zoomV(4, 0.34, 0.09),
      pairs: plateV(5),
      parZoom: zoomV(5, 0.7, 0.22),
      calib: plateV(6),
      // the fences stand up along the stripes: a lower view from the side, so that they do not hide each other
      calibSide: [V(0.3, LVY(6) + 0.9, 0), 1.0, 0.5, 8.6, 5.0, 'e'],
      // the same from nearer, at the far end of the third stripe, where one row is turned into a post
      rowSide: [V(1.3, LVY(6) + 0.7, -1.3), 1.0, 0.5, 4.4, 3.8, 'e'],
      // the window the tour holds still; the west half of the window that holds B; the plate up to the bold
      // column of the third stripe, on which the window's straight piece is drawn
      winZoom: [V(-0.2, LVY(6) + TOP, -MW_ALL.centres[WIN_AT] + 0.1), TH, 1.0, 6.4, 3.4, 'e'],
      // the first three windows, at the bottom of the plate
      winLow: [V(-0.2, LVY(6) + TOP, -MW_ALL.centres[1] + 0.1), TH, 1.0, 6.4, 4.4, 'e'],
      winB: [V(BX - 0.55, LVY(6) + TOP, -MW_ALL.centres[2] + 0.1), TH, 1.0, 3.4, 3.2, 'e'],
      colZoom: [V(-0.52, LVY(6) + TOP, 0.35), TH, 0.95, 6.15, 7.1, 'e'],
      report: plateV(7),
      // A and B on the report, with B's arrow
      reAB: [V(0, LVY(7) + TOP, 0.3), TH, 0.95, 2.6, 4.0, 'e'],
      // the report with its side profiles
      reWalls: [V(0.5, LVY(7) + 0.5, 0.3), 0.55, 0.62, 10.4, 9.8, 'e'],
      recapLow: [V(0, LVY(0.5), 0), 0.55, 0.42, 11.8, 7.8, 'e'],
      recapMid: [V(0, LVY(2.5), 0), 0.55, 0.42, 11.8, 7.8, 'e'],
      recapHigh: [V(0, LVY(4.5), 0), 0.55, 0.42, 11.8, 7.8, 'e'],
      recapTop: [V(0, LVY(6.5), 0), 0.55, 0.42, 11.8, 7.8, 'e']
    };
    // Where each free-mode marker sits: at the front-left corner of its plate, so that the markers read as
    // a list from the bottom of the stack to the top.
    const MARK = {};
    PLACES.forEach((p, k) => { MARK[p] = V(-PW / 2, LVY(k) + 0.05, PD / 2); });
    // Fit a view into the room the story leaves for the subject (g.room, in px of the canvas) and put
    // the subject next to the note. At distance r the screen shows 0.6498 r units of height (fov 36°),
    // so w units fill the room's width at r = w × vh / (0.6498 × room width); 8 % is left for perspective.
    const UNIT = 0.6498;
    g.flySpot = (key, quick) => {
      const v = VIEWS[key];
      if (!v) return;
      g.manual = false;
      g.atHome = false;
      const rm = g.room || { l: 0.3 * g.vw, t: 0.1 * g.vh, r: 0.94 * g.vw, b: 0.9 * g.vh };
      const rw = Math.max(150, rm.r - rm.l);
      const rh = Math.max(150, rm.b - rm.t);
      const fitW = v[3] * g.vh / (UNIT * rw) * 1.08;
      const fitH = v[4] * g.vh / (UNIT * rh) * 1.08;
      const r = Math.max(fitW, fitH);
      // the subject's size on screen, and its place in the room: against the side the note is on
      const sw = rw * fitW / r;
      const sh = rh * fitH / r;
      const dock = g.dock || v[5];
      let cx = (rm.l + rm.r) / 2;
      let cy = (rm.t + rm.b) / 2;
      if (dock === 'e') cx = rm.r - sw / 2;
      else if (dock === 'w') cx = rm.l + sw / 2;
      else if (dock === 's') cy = rm.b - sh / 2;
      else if (dock === 'n') cy = rm.t + sh / 2;
      // where the subject's box lands: the story puts the note against it and routes the leader around it
      g.subjectBox = { l: cx - sw / 2, t: cy - sh / 2, r: cx + sw / 2, b: cy + sh / 2 };
      shift.tx = cx - g.vw / 2;
      shift.ty = g.vh / 2 - cy;
      flyCam(v[0].clone(), v[1], v[2], r, quick ? 0.5 : 1.2);
    };
    // the subject's box on screen while the camera is the tour's (null once the reader has moved it)
    g.spotBox = () => (g.manual ? null : g.subjectBox || null);
    g.viewDock = (key) => (VIEWS[key] ? VIEWS[key][5] : 'e');
    // the subject's width and height in scene units, for the story to weigh where the note should go
    g.viewSize = (key) => (VIEWS[key] ? [VIEWS[key][3], VIEWS[key][4]] : null);
    // Whether the model goes on beyond a view's box on its top and left sides: a note placed there would
    // cover the rest of the model rather than empty space. A plate's view has nothing above it (the plates
    // above fade out); the recap's views of a few plates have the rest of the stack above them.
    g.viewCovers = (key) => {
      if (!VIEWS[key]) return { n: true, w: true };
      return { n: /^recap(Low|Mid|High)$/.test(key), w: false };
    };
    // Where an anchor lies in a view's box: [across from the left, down from the top], as fractions of the
    // box, seen at the view's angle (perspective left out). The story puts the note on the side of the
    // subject nearest the part the beat is about, so that the leader between them stays short.
    g.anchorIn = (key, view) => {
      const v = VIEWS[view];
      const a = ANCH[key];
      if (!v || !a) return null;
      if (a.fn) {
        const p = a.fn();
        if (!p) return null;
        aW.copy(p);
      } else aW.copy(a.p);
      if (a.obj) {
        a.obj.updateMatrixWorld();
        a.obj.localToWorld(aW);
      }
      aW.sub(v[0]);
      const st = Math.sin(v[1]);
      const ct = Math.cos(v[1]);
      const sp = Math.sin(v[2]);
      // the camera's right and up directions at that angle
      const X = aW.x * ct - aW.z * st;
      const Y = -aW.x * sp * st + aW.y * Math.cos(v[2]) - aW.z * sp * ct;
      return [0.5 + X / v[3], 0.5 - Y / v[4]];
    };
    g.flyHome = (quick) => {
      g.manual = false;
      g.atHome = true;
      g.subjectBox = null;
      const hv = homeView();
      flyCam(hv.target, hv.theta, hv.phi, hv.r, quick ? 0.5 : 1.2);
    };
    g.zoom = (k) => {
      g.manual = true;
      flyCam(camS.target, camS.theta, camS.phi, clamp(camS.r * k, 0.3, 80), 0.45);
    };

    const projCam = new T.PerspectiveCamera(36, 1, 0.05, 220);
    const aW = new T.Vector3();
    const aP = new T.Vector3();
    // Where an anchor is on screen: now, or (final) once the camera flight and the view shift have settled.
    g.screenOf = (key, final) => {
      const a = ANCH[key];
      if (!a) return null;
      if (a.fn) {
        const p = a.fn();
        if (!p) return { x: 0, y: 0, vis: false };
        aW.copy(p);
      } else aW.copy(a.p);
      if (a.obj) {
        if (!a.obj.visible && !final) return { x: 0, y: 0, vis: false };
        a.obj.updateMatrixWorld();
        a.obj.localToWorld(aW);
      }
      let cam = camera;
      if (final) {
        const s = tween.active ? tween.to : camS;
        const cp = Math.cos(s.phi);
        projCam.fov = camera.fov;
        projCam.aspect = camera.aspect;
        projCam.position.set(s.target.x + s.r * cp * Math.sin(s.theta), s.target.y + s.r * Math.sin(s.phi), s.target.z + s.r * cp * Math.cos(s.theta));
        projCam.lookAt(s.target);
        if (Math.abs(shift.tx) + Math.abs(shift.ty) > 0.5) projCam.setViewOffset(g.vw, g.vh, -shift.tx, shift.ty, g.vw, g.vh);
        else projCam.clearViewOffset();
        projCam.updateProjectionMatrix();
        projCam.updateMatrixWorld();
        cam = projCam;
      }
      aP.copy(aW).project(cam);
      const x = (aP.x + 1) / 2 * g.vw;
      const y = (1 - aP.y) / 2 * g.vh;
      return { x: x, y: y, vis: aP.z > -1 && aP.z < 1 && x > -2 && x < g.vw + 2 && y > -2 && y < g.vh + 2 };
    };
    const applyCam = () => {
      const cp = Math.cos(camS.phi);
      camera.position.set(
        camS.target.x + camS.r * cp * Math.sin(camS.theta),
        camS.target.y + camS.r * Math.sin(camS.phi),
        camS.target.z + camS.r * cp * Math.cos(camS.theta)
      );
      camera.lookAt(camS.target);
      // The fog dims only what lies well behind the subject, wherever the camera stands: a phone's short
      // room puts the camera far back for a tall view, and fog fixed at 40 units then greyed the whole model.
      scene.fog.near = Math.max(40, camS.r + 14);
      scene.fog.far = scene.fog.near + 60;
      const k = g.calm ? 1 : 0.12;
      shift.x += (shift.tx - shift.x) * k;
      shift.y += (shift.ty - shift.y) * k;
      if (Math.abs(shift.x) + Math.abs(shift.y) > 0.5) camera.setViewOffset(g.vw, g.vh, -shift.x, shift.y, g.vw, g.vh);
      else camera.clearViewOffset();
    };

    // ---------- input ----------
    const ray = new T.Raycaster();
    const ndc = new T.Vector2();
    // The part under a point of the screen (a region whose condition does not hold is skipped).
    const pickObj = (px, py) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 1 || rect.height < 1) return null;
      ndc.set(((px - rect.left) / rect.width) * 2 - 1, -((py - rect.top) / rect.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      const live = pickList.filter((m) => !m.userData.when || m.userData.when());
      const hits = ray.intersectObjects(live, false);
      return hits.length ? hits[0].object : null;
    };
    const pickAt = (px, py) => {
      const o = pickObj(px, py);
      return o ? o.userData.part : null;
    };
    const ptr = { map: new Map(), mode: null, moved: 0, pinchD: 0, mid: null };
    const pan = (dx, dy) => {
      const hgt = Math.max(1, canvas.clientHeight);
      const scale = 2 * camS.r * Math.tan(T.MathUtils.degToRad(camera.fov / 2)) / hgt;
      const right = new T.Vector3().setFromMatrixColumn(camera.matrix, 0);
      const upv = new T.Vector3().setFromMatrixColumn(camera.matrix, 1);
      camS.target.addScaledVector(right, -dx * scale).addScaledVector(upv, dy * scale);
    };
    const twoPts = () => {
      const a = Array.from(ptr.map.values());
      return { d: Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y), mx: (a[0].x + a[1].x) / 2, my: (a[0].y + a[1].y) / 2 };
    };
    const clearHover = () => {
      g.hoverReq = null;
      g.hover = null;
      g.hoverObj = null;
      g.hoverPt = null;
    };
    canvas.addEventListener('pointerdown', (e) => {
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      }
      ptr.map.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (ptr.map.size === 1) {
        ptr.mode = (e.button === 2 || e.button === 1 || e.shiftKey) ? 'pan' : 'orbit';
        ptr.moved = 0;
      } else if (ptr.map.size === 2) {
        ptr.mode = 'pinch';
        const tp = twoPts();
        ptr.pinchD = tp.d;
        ptr.mid = { x: tp.mx, y: tp.my };
      }
      tween.active = false;
      clearHover();
      canvas.style.cursor = 'grabbing';
    });
    canvas.addEventListener('pointermove', (e) => {
      const p = ptr.map.get(e.pointerId);
      if (!p) {
        if (e.pointerType === 'mouse') g.hoverReq = { x: e.clientX, y: e.clientY };
        return;
      }
      const dx = e.clientX - p.x;
      const dy = e.clientY - p.y;
      p.x = e.clientX;
      p.y = e.clientY;
      ptr.moved += Math.abs(dx) + Math.abs(dy);
      if (ptr.moved > 6 && ptr.mode !== 'none') g.manual = true;
      if (ptr.mode === 'orbit') {
        camS.theta -= dx * 0.0055;
        camS.phi = clamp(camS.phi + dy * 0.0045, -0.6, 1.45);
      } else if (ptr.mode === 'pan') {
        pan(dx, dy);
      } else if (ptr.mode === 'pinch' && ptr.map.size >= 2) {
        const tp = twoPts();
        if (ptr.pinchD > 0 && tp.d > 0) camS.r = clamp(camS.r * ptr.pinchD / tp.d, 0.3, 80);
        ptr.pinchD = tp.d;
        if (ptr.mid) pan(tp.mx - ptr.mid.x, tp.my - ptr.mid.y);
        ptr.mid = { x: tp.mx, y: tp.my };
      }
    });
    const onUp = (e) => {
      const had = ptr.map.has(e.pointerId);
      ptr.map.delete(e.pointerId);
      if (!had) return;
      if (ptr.map.size === 0) {
        const wasClick = ptr.moved < 6 && (ptr.mode === 'orbit' || ptr.mode === 'pan') && e.type === 'pointerup';
        ptr.mode = null;
        canvas.style.cursor = 'grab';
        if (wasClick) onPick(pickAt(e.clientX, e.clientY));
        if (e.pointerType === 'mouse') g.hoverReq = { x: e.clientX, y: e.clientY };
      } else {
        ptr.mode = 'none';
      }
    };
    canvas.addEventListener('pointerup', onUp);
    canvas.addEventListener('pointercancel', onUp);
    canvas.addEventListener('pointerleave', clearHover);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      tween.active = false;
      g.manual = true;
      const k = Math.exp(e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0012));
      camS.r = clamp(camS.r * k, 0.3, 80);
    }, { passive: false });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    let firstSize = true;
    const resize = () => {
      const w = Math.max(1, vp.clientWidth);
      const h = Math.max(1, vp.clientHeight);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      g.vw = w;
      g.vh = h;
      if (firstSize) {
        firstSize = false;
        const hv = homeView();
        camS.target.copy(hv.target);
        camS.theta = hv.theta;
        camS.phi = hv.phi;
        camS.r = hv.r;
      }
    };
    resize();
    if (window.ResizeObserver) new ResizeObserver(resize).observe(vp);
    else window.addEventListener('resize', resize);

    // ---------- free-mode markers ----------
    // A marker is a numbered circle on its part with the part's name beside it. The circles stay on their
    // parts, shown only where no panel covers them (g.clip, from the story). Each name then points away from
    // the middle of the model (right of a circle right of the middle, left of one left of it), or else takes
    // the other side, above or below, whichever first covers no other marker and no panel; where none is
    // free it stays behind the number until the marker is hovered or focused. While the reader turns the
    // model a name keeps its place as long as that stays free, so names do not jump about; during the
    // camera's own flights every name is placed afresh, so none keeps a place it took on the way.
    const mPt = [];
    const mBox = [];
    const updateMarkers = () => {
      if (!g.labelsOn || !g.markerEls) return;
      const lim = g.clip || { l: -60, t: -20, r: g.vw + 20, b: g.vh + 20 };
      const els = g.markerEls;
      mBox.length = 0;
      els.forEach((el, i) => {
        mPt[i] = null;
        const at = MARK[el.getAttribute('data-marker')];
        if (!at) return;
        tmpV.copy(at).project(camera);
        const x = (tmpV.x + 1) / 2 * g.vw;
        const y = (1 - tmpV.y) / 2 * g.vh;
        if (tmpV.z > -1 && tmpV.z < 1 && x > lim.l && x < lim.r && y > lim.t && y < lim.b) {
          mPt[i] = [x, y];
          mBox.push({ l: x - 13, t: y - 13, r: x + 13, b: y + 13 });
        }
      });
      const taken = (q) => q.l < lim.l || q.r > lim.r || q.t < lim.t || q.b > lim.b
        || mBox.some((o) => q.l < o.r && q.r > o.l && q.t < o.b && q.b > o.t);
      // the camera's target is the middle of the stack (or of the part the camera is on)
      const mid = g.vw / 2 + shift.x;
      // names in the markers' order, the chosen step's marker first
      const sel = els.findIndex((el) => el.classList.contains('is-sel'));
      const order = els.map((el, i) => i);
      if (sel > 0) order.unshift(order.splice(sel, 1)[0]);
      order.forEach((i) => {
        const el = els[i];
        const p = mPt[i];
        if (!p) {
          if (el.style.visibility !== 'hidden') el.style.visibility = 'hidden';
          return;
        }
        const nm = el.lastChild;
        if (!el.lmW) { el.lmW = nm.offsetWidth; el.lmH = nm.offsetHeight; }
        const w = el.lmW || 80;
        const h = (el.lmH || 22) / 2;
        const rectOf = (s) => (s === 'e' ? { l: p[0] + 17, t: p[1] - h, r: p[0] + 19 + w, b: p[1] + h }
          : s === 'w' ? { l: p[0] - 19 - w, t: p[1] - h, r: p[0] - 17, b: p[1] + h }
            : s === 'n' ? { l: p[0] - w / 2, t: p[1] - 17 - 2 * h, r: p[0] + w / 2, b: p[1] - 17 }
              : { l: p[0] - w / 2, t: p[1] + 17, r: p[0] + w / 2, b: p[1] + 17 + 2 * h });
        const was = el.getAttribute('data-name');
        const sides = p[0] < mid - 20 ? ['w', 'e', 'n', 's'] : ['e', 'w', 'n', 's'];
        if (!tween.active && sides.indexOf(was) > 0) sides.unshift(sides.splice(sides.indexOf(was), 1)[0]);
        let side = 'off';
        for (const s of sides) {
          const q = rectOf(s);
          if (!taken(q)) { side = s; mBox.push(q); break; }
        }
        if (side !== was) el.setAttribute('data-name', side);
        el.style.visibility = 'visible';
        el.style.transform = 'translate(' + (side === 'w' ? p[0] - w - 6 : p[0]).toFixed(1) + 'px, ' + p[1].toFixed(1) + 'px)';
      });
    };

    // ---------- main loop ----------
    // The hovered part is outlined, so that a reader sees which part a click would open before clicking.
    const hoverOutline = () => {
      const o = g.hoverObj;
      hlBox.visible = !!o && g.hoverOn !== false;
      if (!hlBox.visible) return;
      const s = o.userData.size;
      hlBox.position.copy(o.position);
      hlBox.scale.set(s[0] + 0.04, s[1] + 0.04, s[2] + 0.04);
      hlBox.material.opacity = g.hover === g.curPlace ? 0.22 : 0.5;
    };
    const clock = new T.Clock();
    const step = (dt) => {
      g.time += dt;
      g.ct += dt;
      g.st += dt;
      if (tween.active) {
        tween.t += dt / tween.dur;
        const e = ease(Math.min(1, tween.t));
        camS.target.copy(tween.from.target).lerp(tween.to.target, e);
        camS.theta = lerp(tween.from.theta, tween.to.theta, e);
        camS.phi = lerp(tween.from.phi, tween.to.phi, e);
        camS.r = lerp(tween.from.r, tween.to.r, e);
        if (tween.t >= 1) tween.active = false;
      } else if (g.autoRotate && !g.manual && !g.calm && ptr.map.size === 0) {
        // the sway about the guided view (see SWAY)
        camS.theta += SWAY * (Math.sin((swayT + dt) * SWAY_W) - Math.sin(swayT * SWAY_W));
        swayT += dt;
      }
      applyCam();
      direct();
      apply(dt);
      fadeMats(dt);
      if (g.hoverReq && ptr.map.size === 0) {
        const req = g.hoverReq;
        g.hoverReq = null;
        const o = pickObj(req.x, req.y);
        const rect = canvas.getBoundingClientRect();
        g.hoverObj = o;
        g.hover = o ? o.userData.part : null;
        g.hoverPt = o ? { x: req.x - rect.left, y: req.y - rect.top } : null;
        canvas.style.cursor = o ? 'pointer' : 'grab';
      }
      hoverOutline();
    };
    const draw = () => {
      renderer.render(scene, camera);
      updateMarkers();
      if (g.onFrame) g.onFrame();
    };
    const loop = () => {
      requestAnimationFrame(loop);
      // g.frozen (a check's hook): the clocks stand still between frames, so that a picture taken after
      // g.advance shows that very instant
      const dt = Math.min(clock.getDelta(), 0.05);
      step(g.frozen ? 0 : dt);
      draw();
    };

    // Apply the props the story passes in.
    const sameRoom = (a, b) => !!a && !!b && Math.abs(a.l - b.l) < 3 && Math.abs(a.r - b.r) < 3 && Math.abs(a.t - b.t) < 3 && Math.abs(a.b - b.b) < 3;
    g.sync = (e) => {
      // The story hears of a window resize (its 'resize' event) before this view's ResizeObserver does: take
      // the new size first, or the views fitted below would use the old one (a turned tablet kept the old fit).
      if (Math.max(1, vp.clientWidth) !== g.vw || Math.max(1, vp.clientHeight) !== g.vh) resize();
      // Free exploration starts from the whole model, where every marker fits; leaving it returns to the
      // guided view of the current beat.
      const freeNow = !!e.labelsOn;
      const freeChanged = freeNow !== g.labelsOn && g.cmdN !== undefined;
      g.labelsOn = freeNow;
      g.clip = e.clip || null;
      g.autoRotate = !!e.autoRotate;
      g.focus = !!e.focus;
      g.calm = !!e.calm;
      g.curPlace = e.place || null;
      const roomChanged = !sameRoom(e.room, g.room) || (e.dock || null) !== g.dock;
      g.room = e.room || null;
      g.dock = e.dock || null;
      const sel = e.sel || null;
      const spot = e.spot || null;   // step id and beat: a new beat restarts the beat clock st
      g.beat = e.beat || 0;
      g.pb = e.pb || 0;
      g.dir = e.dir || null;
      g.ph = e.ph == null ? 0 : e.ph;
      g.emph = e.emph || null;
      const viewChanged = (e.view || null) !== g.view;
      g.view = e.view || null;
      // A new step, a changed view or 시점 초기화 restores the guided view; a beat that keeps the
      // view leaves the camera alone, and a beat reached by playback moves it only if the learner
      // has not taken it over. When only the room for the subject changed, the view is refitted.
      let force = false;
      if (e.fly && e.fly.n !== g.flyN) {
        force = g.flyN !== undefined;
        g.flyN = e.fly.n;
      }
      const selChanged = g.sel !== sel;
      if (selChanged) {
        g.sel = sel;
        g.ct = 0;
      }
      if (!sel || freeNow) {
        // the intro centres the model in the room beside the intro card, 자유 탐색 in the room no panel covers
        if (g.room) {
          shift.tx = (g.room.l + g.room.r) / 2 - g.vw / 2;
          shift.ty = g.vh / 2 - (g.room.t + g.room.b) / 2;
        } else if (freeNow) {
          shift.tx = 0;
          shift.ty = 0;
        }
      }
      // Entering 자유 탐색, or leaving it before any step, shows the whole model; leaving it from a step returns
      // to that step's view. A changed room refits the view the camera is in, unless the reader has moved it.
      // In 자유 탐색 a marker opens its part's step and the camera flies to that part.
      if (freeChanged && (freeNow || !sel)) g.flyHome();
      else if (sel && (selChanged || force || freeChanged || (viewChanged && !g.manual))) g.flySpot(g.view);
      else if ((freeNow || !sel) && g.atHome !== false && roomChanged && !g.manual) g.flyHome(true);
      else if (sel && roomChanged && !g.manual) g.flySpot(g.view, true);
      if (spot !== g.spot || selChanged) g.st = 0;
      g.spot = spot;
      if (e.replay && e.replay.n !== g.replayN) {
        if (g.replayN !== undefined) { g.st = 0; g.ct = 0; }
        g.replayN = e.replay.n;
      }
      const c = e.command;
      if (c && c.n !== g.cmdN) {
        g.cmdN = c.n;
        if (c.type === 'home') g.flyHome();
        else if (c.type === 'zoomIn') g.zoom(0.72);
        else if (c.type === 'zoomOut') g.zoom(1.38);
      }
    };
    // What the close-ups and the values shown on the model need: the state the 3D view drew this frame.
    // st: the beat clock as the directors use it (it starts again when a motion has played and rested)
    g.live = () => ({ S: S, sel: g.sel, beat: g.pb || 0, dir: g.dir, ph: g.ph, st: g.lt, ct: g.ct, time: g.time });
    // The model as the beat just chosen starts: the story calls this before it places the note, so that an
    // anchor that follows a moving part (a window, a dot) is where the beat puts it, not where the last beat left it.
    g.prime = () => { direct(); first = true; apply(); };
    // Deterministic stepping for tests: advance the scene clock without waiting for frames.
    g.advance = (sec) => {
      const n = Math.max(1, Math.round(sec / 0.05));
      for (let i = 0; i < n; i++) step(0.05);
      draw();
    };
    // Hover by a test: the part under a point of the canvas (in px from its top left), as a mouse would.
    g.hoverAt = (x, y) => {
      const rect = canvas.getBoundingClientRect();
      g.hoverReq = { x: rect.left + x, y: rect.top + y };
    };

    requestAnimationFrame(loop);
    return g;
  }

