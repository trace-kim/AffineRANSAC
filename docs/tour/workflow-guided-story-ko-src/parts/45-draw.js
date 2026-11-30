  const lerp = (a, b, t) => a + (b - a) * t;
  // Entrance of something t0 s after the beat starts, over d s (0 → 1, then holds).
  const ent = (L, t0, d) => smooth(clamp01((L.st - t0) / (d || 0.6)));
  const box = (p, x, y, w, h, label, o) => {
    o = o || {};
    p.rect(x, y, w, h, o.fill || C.body, o.edge || C.line, 5);
    if (label) p.text(label, x + w / 2, y + h / 2 + 4, { align: 'center', size: o.size || 11, w: o.w || 600, color: o.color || C.text });
  };
  const checkMark = (p, x, y, s, color) => p.line([[x - s, y], [x - s * 0.3, y + s * 0.7], [x + s, y - s * 0.8]], color, 2);
  const crossMark = (p, x, y, s, color) => { p.line([[x - s, y - s], [x + s, y + s]], color, 2); p.line([[x - s, y + s], [x + s, y - s]], color, 2); };
  const comma = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  // A plot frame: the box and the axis names.
  const plotFrame = (p, x, y, w, h, xl, yl) => {
    p.rect(x, y, w, h, '#10131A', C.grid, 4);
    if (xl) p.text(xl, x + w, y + h + 12, { align: 'right', size: 9.5, color: C.mute });
    if (yl) p.text(yl, x + 3, y - 4, { size: 9.5, color: C.mute });
  };
  // An SEM contact hole as the images show it: dark with a bright rim.
  const hole = (p, x, y, r, a) => {
    p.dot(x, y, r + 1.6, '#C9CED8', a);
    p.dot(x, y, r, '#141820', a);
  };
  const octPts = (x, y, r) => Array.from({ length: 8 }, (_, i) => [x + r * Math.cos(Math.PI / 8 + i * Math.PI / 4), y - r * Math.sin(Math.PI / 8 + i * Math.PI / 4)]);
  // a brightness profile across an edge (illustrative): dark inside, a bright rim, grey outside
  const profileAt = (u) => (u < 0 ? 40 + 175 * Math.exp(-Math.pow(u / 1.3, 2)) : 96 + 120 * Math.exp(-Math.pow(u / 1.6, 2)));
  // fixed noise for the drawn profiles
  const NZ = Array.from({ length: 64 }, (_, i) => Math.sin(i * 12.9898 + 4.1) * 43758.5453 % 1);
  // a zigzag between two points: the spring of a pair
  const spring = (p, a, b, color, w) => {
    const n = 7;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len0 = Math.hypot(dx, dy) || 1;
    const nx = -dy / len0;
    const ny = dx / len0;
    const pts = [a];
    for (let i = 1; i < n; i++) {
      const f = i / n;
      const s = (i % 2 ? 1 : -1) * 3;
      pts.push([a[0] + dx * f + nx * s, a[1] + dy * f + ny * s]);
    }
    pts.push(b);
    p.line(pts, color, w || 1.2);
  };
  // The four parts of an affine as squares pushed out of shape (greatly exaggerated), each with its name and,
  // if given, a value under it.
  const TERMS = [['평행 이동', (x, y) => [x + 6, y - 4]], ['배율', (x, y) => [x * 1.18, y * 1.18]],
    ['회전', (x, y) => [x * Math.cos(0.2) - y * Math.sin(0.2), x * Math.sin(0.2) + y * Math.cos(0.2)]], ['직교도', (x, y) => [x + 0.3 * y, y]]];
  const termSquares = (p, L, vals, y0) => {
    TERMS.forEach((it, i) => {
      const cx = 40 + i * 73.5;
      const cy = y0;
      const sq = [[-19, -19], [19, -19], [19, 19], [-19, 19]];
      p.poly(sq.map((q) => [cx + q[0], cy + q[1]]), null, C.faint);
      p.fade(ent(L, 0.3 + i * 0.3, 0.5));
      p.poly(sq.map((q) => { const r = it[1](q[0], q[1]); return [cx + r[0], cy + r[1]]; }), 'rgba(255,180,110,0.15)', C.err);
      p.text(it[0], cx, y0 + 44, { align: 'center', size: 11.5, w: 700 });
      if (vals) p.text(vals[i], cx, y0 + 60, { align: 'center', size: 9.5, w: 600, color: C.A });
      p.fade(1);
    });
  };
  // the example's affine G in the units the repository reports: 1 scene unit is 1280 nm
  const G_TERMS = (() => {
    const mx = G_FIN[1] / 1280;
    const my = G_FIN[5] / 1280;
    const rx = G_FIN[4] / 1280;
    const ry = -G_FIN[2] / 1280;
    const deg = (r) => (r * 180 / Math.PI).toFixed(3) + '°';
    return ['(' + f1(G_FIN[0]) + ', ' + f1(G_FIN[3]) + ') nm', 'x ' + Math.round(mx * 1e6) + ' · y ' + Math.round(my * 1e6) + ' ppm', deg((rx + ry) / 2), deg(rx - ry)];
  })();

  // Close-ups shown in the note for what the 3D model cannot show by itself: a ratio, a profile, a
  // comparison, a chart. Each is drawn every frame from lm.live() (the same instant as the 3D view);
  // L.beat is the stage the beat asks for. Logical size 300 × 170.
  const DRAW = {
    // intro: the measured area, one image in it, one hole in the image (the error drawn far larger than to scale)
    scaleGap(p, L) {
      // the measured area, cut into images
      p.text('측정 영역', 50, 22, { align: 'center', size: 10.5, w: 700 });
      p.rect(10, 30, 80, 80, '#3C434F', C.line, 2);
      for (let i = 1; i < 5; i++) {
        p.line([[10 + i * 16, 30], [10 + i * 16, 110]], 'rgba(255,255,255,0.16)', 0.7);
        p.line([[10, 30 + i * 16], [90, 30 + i * 16]], 'rgba(255,255,255,0.16)', 0.7);
      }
      p.rect(58, 46, 16, 16, 'rgba(242,194,101,0.55)', C.amber);
      // one image
      p.fade(ent(L, 0.4, 0.5));
      p.line([[74, 46], [112, 30]], C.amber, 0.8, [3, 3]);
      p.line([[74, 62], [112, 110]], C.amber, 0.8, [3, 3]);
      p.text('이미지 한 장', 152, 22, { align: 'center', size: 10.5, w: 700, color: C.amber });
      p.rect(112, 30, 80, 80, '#4A515E', C.amber, 2);
      for (let j = 0; j < 5; j++) for (let i = 0; i < 5; i++) hole(p, 122 + i * 15, 40 + j * 15, 3.6);
      p.text('폭 2.88 µm (예)', 152, 124, { align: 'center', size: 10, color: C.mute });
      // one hole
      p.fade(ent(L, 1.0, 0.5));
      const hx = 122 + 3 * 15;
      const hy = 40 + 1 * 15;
      const zx = 250;
      const zy = 70;
      const zr = 38;
      p.ring(hx, hy, 6.5, C.A, 1.2);
      p.line([[hx + 6, hy - 3], [zx - zr * 0.8, zy - zr * 0.6]], C.A, 0.8, [3, 3]);
      p.line([[hx + 6, hy + 3], [zx - zr * 0.8, zy + zr * 0.6]], C.A, 0.8, [3, 3]);
      p.clipCircle(zx, zy, zr);
      p.rect(zx - zr, zy - zr, 2 * zr, 2 * zr, '#4A515E');
      hole(p, zx + 6, zy - 4, 22);
      p.poly(octPts(zx, zy, 24), null, C.des);
      p.unclip();
      p.ring(zx, zy, zr, C.A, 1.4);
      p.arrow(zx, zy, zx + 6, zy - 4, C.A, 1.6, 5);
      p.text('패턴 하나', zx, 22, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.text('오차: nm 단위', zx, 124, { align: 'center', size: 10, color: C.mute });
      p.fade(ent(L, 1.6, 0.5));
      p.text('오차 1 nm는 이미지 폭의 약 3,000분의 1입니다', 150, 156, { align: 'center', size: 10.5, w: 700, color: C.text });
      p.fade(1);
    },

    // acquire: the three things that come with one image, tied by its number
    files(p, L) {
      const rows = [['이미지 파일', '…6.jpg', C.white], ['메타데이터', '위치 X, Y · 시야', C.amber], ['설계 조각 (OASIS)', 'SA…6.oas', C.des]];
      rows.forEach((r, i) => {
        const y = 22 + i * 40;
        p.fade(ent(L, 0.2 + i * 0.35, 0.4));
        box(p, 14, y, 216, 30, null, { fill: '#161A22' });
        p.text(r[0], 24, y + 19, { size: 10.5, color: C.mute });
        p.text(r[1], 220, y + 19, { align: 'right', size: 11.5, w: 700, color: r[2] });
      });
      p.fade(ent(L, 1.4, 0.5));
      p.line([[232, 37], [248, 37], [248, 117], [232, 117]], C.A, 1.2, [3, 3]);
      p.line([[232, 77], [248, 77]], C.A, 1.2, [3, 3]);
      p.text('이미지', 272, 70, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.text('6의 것', 272, 85, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.fade(ent(L, 2.0, 0.5));
      p.text('이름 끝의 번호가 같은 이미지와 OASIS 파일이 한 쌍입니다', 150, 158, { align: 'center', size: 10, color: C.mute });
      p.fade(1);
    },

    // detect: the brightness histogram and the threshold that splits it
    otsu(p, L) {
      const x0 = 20;
      const y0 = 26;
      const w = 260;
      const h = 100;
      plotFrame(p, x0, y0, w, h, '밝기 →', '픽셀 수');
      const hist = (v) => 0.55 * Math.exp(-Math.pow((v - 0.18) / 0.06, 2)) + 1.0 * Math.exp(-Math.pow((v - 0.42) / 0.09, 2)) + 0.28 * Math.exp(-Math.pow((v - 0.82) / 0.06, 2));
      for (let i = 0; i < 52; i++) {
        const v = (i + 0.5) / 52;
        const bh = hist(v) * (h - 12);
        p.rect(x0 + i * w / 52 + 0.5, y0 + h - bh, w / 52 - 1, bh, v < 0.29 ? '#5D57A6' : '#5B6272');
      }
      const k = ent(L, 0.5, 1.4);
      const tx = x0 + w * lerp(0.62, 0.29, k);
      p.line([[tx, y0 - 2], [tx, y0 + h + 2]], C.A, 2);
      p.fade(ent(L, 2.0, 0.5));
      p.text('임계값', tx + 5, y0 + 13, { size: 11, w: 700, color: C.A });
      p.text('구멍 안', x0 + w * 0.18, y0 + h + 14, { align: 'center', size: 10, color: C.hot });
      p.text('배경', x0 + w * 0.42, y0 + h + 14, { align: 'center', size: 10, color: C.mute });
      p.text('밝은 띠', x0 + w * 0.82, y0 + h + 14, { align: 'center', size: 10, color: C.mute });
      p.text('두 무리로 가장 잘 나뉘는 값을 자동으로 고릅니다 (Otsu)', 150, 162, { align: 'center', size: 10.5, color: C.text });
      p.fade(1);
    },

    // detect: the profile across the edge and the mid-level crossing
    edgeProfile(p, L) {
      const x0 = 26;
      const y0 = 20;
      const w = 252;
      const h = 112;
      plotFrame(p, x0, y0, w, h, '구멍 바깥쪽 →', '밝기');
      const X = (u) => x0 + (u + 5) / 10 * w;
      const Y = (v) => y0 + h - (v - 20) / 220 * h;
      const pts = [];
      for (let i = 0; i <= 40; i++) {
        const u = -5 + i / 4;
        pts.push([X(u), Y(profileAt(u) + 6 * NZ[i])]);
      }
      p.line(pts, C.white, 1.6);
      const k = ent(L, 0.8, 0.6);
      p.fade(k);
      const lo = 46;
      const hi = 212;
      p.line([[x0, Y(lo)], [x0 + w, Y(lo)]], C.hot, 1, [4, 3]);
      p.line([[x0, Y(hi)], [x0 + w, Y(hi)]], C.hot, 1, [4, 3]);
      p.text('구멍 안의 밝기', x0 + 4, Y(lo) - 4, { size: 10, color: C.hot });
      p.text('밝은 띠의 밝기', x0 + w - 4, Y(hi) - 4, { align: 'right', size: 10, color: C.hot });
      p.fade(ent(L, 1.6, 0.6));
      const mid = (lo + hi) / 2;
      p.line([[x0, Y(mid)], [x0 + w, Y(mid)]], C.A, 1.3);
      // the crossing on the rising side
      let u = -3;
      while (u < 0 && profileAt(u) < mid) u += 0.01;
      p.dot(X(u), Y(mid), 4, C.sem);
      p.text('경계', X(u) - 7, Y(mid) + 16, { align: 'right', size: 11.5, w: 700, color: C.sem });
      p.text('중간 밝기', x0 + w - 4, Y(mid) + 13, { align: 'right', size: 10, color: C.A });
      p.fade(1);
      p.text('← 구멍 안쪽', x0, y0 + h + 12, { size: 9.5, color: C.mute });
    },

    // overlap: pixels to nm, then the recorded place added
    frames(p, L) {
      // an image in its own pixel frame
      p.text('이미지 안의 픽셀 좌표', 56, 22, { align: 'center', size: 10, w: 700 });
      p.rect(18, 32, 76, 76, '#3C434F', C.line, 2);
      p.dot(64, 62, 3.4, C.sem);
      p.line([[18, 62], [64, 62]], C.faint, 0.8, [3, 3]);
      p.line([[64, 32], [64, 62]], C.faint, 0.8, [3, 3]);
      p.text('(x, y) 픽셀', 56, 124, { align: 'center', size: 10, color: C.sem });
      // the same point in nm
      p.fade(ent(L, 0.5, 0.5));
      p.arrow(100, 70, 122, 70, C.faint, 1.2, 5);
      p.text('× 픽셀 크기', 111, 58, { align: 'center', size: 9.5, w: 700, color: C.A });
      p.text('nm', 111, 86, { align: 'center', size: 9.5, color: C.mute });
      // laid on the mask at the recorded place
      p.fade(ent(L, 1.2, 0.5));
      p.text('마스크 좌표', 212, 22, { align: 'center', size: 10, w: 700 });
      p.rect(132, 32, 156, 104, '#10131A', C.grid, 3);
      const k = ent(L, 1.6, 0.9);
      const ix = lerp(140, 196, k);
      const iy = lerp(42, 74, k);
      p.rect(ix, iy, 46, 46, 'rgba(242,194,101,0.12)', C.amber, 2);
      p.dot(ix + 28, iy + 18, 3, C.sem);
      p.dot(ix + 23, iy + 23, 1.8, C.amber);
      p.fade(ent(L, 2.4, 0.5));
      p.arrow(140, 128, ix + 22, iy + 25, C.amber, 1.1, 5);
      p.text('+ 기록된 위치', 176, 150, { align: 'center', size: 10, w: 700, color: C.amber });
      p.fade(1);
    },

    // stitch: every pair is a spring between two images; least squares is the layout where the springs are
    // stretched the least in all
    springs(p, L) {
      const k = ent(L, 1.4, 1.6);
      // three images in a row: where they were laid, and where the springs settle
      const from = [[22, 44], [104, 62], [190, 36]];
      const to = [[26, 50], [106, 51], [186, 49]];
      const pos = from.map((a, i) => [lerp(a[0], to[i][0], k), lerp(a[1], to[i][1], k)]);
      const W = 92;
      const H = 62;
      pos.forEach((q, i) => p.rect(q[0], q[1], W, H, i % 2 ? 'rgba(255,155,203,0.10)' : 'rgba(242,194,101,0.10)', i % 2 ? C.pink : C.amber, 3));
      // the holes of each overlap, seen once by each image: a spring between the two sightings
      [0, 1].forEach((i) => {
        [16, 46].forEach((dy) => {
          const a = [pos[i][0] + W - 6, pos[i][1] + dy];
          const b = [pos[i + 1][0] + 6 + (to[i][0] + W - 6 - (to[i + 1][0] + 6)), pos[i + 1][1] + dy + (to[i][1] - to[i + 1][1])];
          spring(p, a, b, C.white, 1.2);
          p.dot(a[0], a[1], 3.2, i % 2 ? C.pink : C.amber);
          p.dot(b[0], b[1], 3.2, i % 2 ? C.amber : C.pink);
        });
      });
      p.text(k < 0.5 ? '쌍마다 용수철 하나: 벌어진 만큼 늘어나 있습니다' : '모든 용수철이 가장 덜 늘어난 배치', 150, 136, { align: 'center', size: 11, w: 700, color: k < 0.5 ? C.text : C.sem });
      p.text('늘어난 길이의 제곱의 합이 가장 작은 배치를 구합니다', 150, 156, { align: 'center', size: 10.5, color: C.mute });
    },

    // design: normal and reversed tone, chosen by which matches the SEM holes
    tone(p, L) {
      const panel = (x, rev, label, sub) => {
        p.rect(x, 22, 116, 92, rev ? 'rgba(108,200,255,0.55)' : '#10131A', C.line, 3);
        for (let j = 0; j < 3; j++) {
          for (let i = 0; i < 4; i++) {
            const qx = x + 18 + i * 27;
            const qy = 42 + j * 27;
            if (rev) p.poly(octPts(qx, qy, 8), '#10131A', null);
            else p.poly(octPts(qx, qy, 8), 'rgba(108,200,255,0.75)', C.des);
          }
        }
        p.text(label, x + 58, 130, { align: 'center', size: 11, w: 700 });
        p.text(sub, x + 58, 145, { align: 'center', size: 10, color: C.mute });
      };
      panel(18, false, '정상 톤', '도형 = 구멍');
      p.fade(ent(L, 0.6, 0.5));
      panel(166, true, '반전 톤', '도형 = 구멍의 바깥쪽');
      p.fade(ent(L, 1.6, 0.5));
      p.text('SEM에서 찾은 컨택홀과 맞는 쪽을 택합니다', 150, 164, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.fade(1);
    },

    // match: what SEM − design is made of
    layers(p, L) {
      p.text('지금 가진 값', 150, 16, { align: 'center', size: 10, color: C.mute });
      box(p, 92, 22, 116, 26, 'SEM − 설계', { fill: '#1A1F29', edge: C.err, color: C.err, size: 12, w: 700 });
      p.text('=', 150, 66, { align: 'center', size: 14, w: 700, color: C.mute });
      const cell = (x, w, title, col, k, glyph) => {
        p.fade(k);
        p.rect(x, 76, w, 50, '#161A22', col, 5);
        glyph(x + w / 2, 94);
        p.text(title, x + w / 2, 120, { align: 'center', size: 10, w: 700, color: col });
      };
      cell(8, 72, '드리프트', C.f1, ent(L, 0.4, 0.4), (cx, cy) => {
        const pts = [];
        for (let i = 0; i <= 22; i++) pts.push([cx - 27 + i * 2.5, cy + 6 * Math.sin(i * 0.45)]);
        p.line(pts, C.f1, 1.6);
      });
      p.fade(ent(L, 0.7, 0.4));
      p.text('+', 89, 106, { align: 'center', size: 13, w: 700, color: C.mute });
      cell(98, 72, '아핀', C.f1, ent(L, 0.8, 0.4), (cx, cy) => {
        p.poly([[cx - 16, cy - 9], [cx + 20, cy - 12], [cx + 15, cy + 10], [cx - 21, cy + 8]], null, C.f1);
        p.poly([[cx - 13, cy - 8], [cx + 13, cy - 8], [cx + 13, cy + 8], [cx - 13, cy + 8]], null, C.faint);
      });
      p.fade(ent(L, 1.3, 0.4));
      p.text('+', 179, 106, { align: 'center', size: 13, w: 700, color: C.mute });
      cell(188, 104, '레지스트레이션 오차', C.A, ent(L, 1.4, 0.4), (cx, cy) => {
        [[-26, 2, 5, -4], [-9, -3, -4, 5], [9, 3, 5, 3], [26, -2, -3, -5]].forEach((q) => p.arrow(cx + q[0], cy + q[1], cx + q[0] + q[2], cy + q[1] + q[3], C.A, 1.3, 4));
      });
      p.fade(ent(L, 2.0, 0.5));
      p.line([[8, 134], [170, 134]], C.f1, 1.2);
      p.text('측정 오차: 다음 두 단계에서 뺍니다', 89, 151, { align: 'center', size: 10.5, w: 700, color: C.f1 });
      p.line([[188, 134], [292, 134]], C.A, 1.2);
      p.text('구하려는 값', 240, 151, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.fade(1);
    },

    // drift: a stripe's row means, its smooth curve, the common line, and the bend between them
    bendMinusLine(p, L) {
      const S = L.S;
      const f = FENCE[2];
      const x0 = 24;
      const y0 = 16;
      const w = 262;
      const h = 114;
      plotFrame(p, x0, y0, w, h, 'y (찍은 순서) →', '행 평균 (x 방향 차이)');
      const ys = f.rows.map((r) => r[0]);
      const X = (Y) => x0 + 6 + (Y - ys[0]) / (ys[ys.length - 1] - ys[0]) * (w - 12);
      const vals = f.rows.map((r) => r[1]).concat(f.curve.map((q) => q[1]));
      const lo = Math.min(...vals);
      const hi = Math.max(...vals);
      const Yv = (v) => y0 + h - 10 - (v - lo) / (hi - lo) * (h - 20);
      const line = (Y) => LINE_X[0] + LINE_X[1] * Y;
      const bend = f.curve.map((q) => q[1] - line(q[0]));
      const sub = S.subT;
      // the bend, shaded between the curve and the line
      p.fade(0.35 * (1 - sub));
      p.poly(f.curve.map((q) => [X(q[0]), Yv(q[1])]).concat(f.curve.slice().reverse().map((q) => [X(q[0]), Yv(line(q[0]))])), C.f2, null);
      p.fade(1);
      f.rows.forEach((r, i) => p.dot(X(r[0]), Yv(r[1] - sub * bend[i]), 2.4, C.white));
      p.line(f.curve.map((q, i) => [X(q[0]), Yv(q[1] - sub * bend[i])]), C.f2, 2);
      p.line([[X(ys[0]), Yv(line(ys[0]))], [X(ys[ys.length - 1]), Yv(line(ys[ys.length - 1]))]], C.white, 1.3, [5, 4]);
      p.text('스트라이프 3의 곡선', x0, y0 + h + 26, { size: 10, w: 700, color: C.f2 });
      p.text('- - 공통 직선', x0 + 104, y0 + h + 26, { size: 10, w: 600 });
      p.text(sub > 0.5 ? '휜 부분을 뺀 뒤' : '색칠한 부분 = 빼는 양', x0 + w, y0 + h + 26, { align: 'right', size: 10, w: 700, color: C.A });
    },

    // ransac: the four parts of an affine
    affineTerms(p, L) {
      p.text('아핀 변환을 이루는 네 가지 (크게 과장한 그림)', 150, 18, { align: 'center', size: 10, color: C.mute });
      termSquares(p, L, null, 76);
      p.fade(ent(L, 1.8, 0.5));
      p.text('회색: 원래 좌표 · 주황: 측정된 좌표', 150, 158, { align: 'center', size: 10, color: C.text });
      p.fade(1);
    },

    // ransac: a straight line fitted to points, one group of which is far off: all points alike against the
    // points that agree
    pull(p, L) {
      const x0 = 22;
      const y0 = 14;
      const w = 256;
      const h = 112;
      p.rect(x0, y0, w, h, '#10131A', C.grid, 4);
      const X = (u) => x0 + 14 + u * (w - 28);
      const Y = (v) => y0 + h - 16 - v * (h - 32);
      const good = [];
      for (let i = 0; i < 15; i++) good.push([i / 14, 0.28 + 0.2 * (i / 14) + 0.035 * NZ[i * 3 + 2]]);
      const bad = [[0.86, 0.95], [0.93, 0.98], [0.99, 0.9]];
      good.forEach((q) => p.dot(X(q[0]), Y(q[1]), 3, C.sem));
      bad.forEach((q) => p.dot(X(q[0]), Y(q[1]), 3.4, C.bad));
      // least squares on all points, and on the points that agree
      const fit = (pts) => {
        let sx = 0; let sy = 0; let sxx = 0; let sxy = 0;
        pts.forEach((q) => { sx += q[0]; sy += q[1]; sxx += q[0] * q[0]; sxy += q[0] * q[1]; });
        const n = pts.length;
        const b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        return [(sy - b * sx) / n, b];
      };
      const fg = fit(good);
      const fa = fit(good.concat(bad));
      const k = ent(L, 0.8, 1.4);
      const cur = [lerp(fg[0], fa[0], k), lerp(fg[1], fa[1], k)];
      p.line([[X(0), Y(fg[0])], [X(1), Y(fg[0] + fg[1])]], C.sem, 1.2, [5, 4], 0.9);
      p.line([[X(0), Y(cur[0])], [X(1), Y(cur[0] + cur[1])]], C.bad, 2);
      p.fade(ent(L, 2.2, 0.5));
      p.text('크게 벗어난 점', X(0.92), Y(0.98) + 24, { align: 'center', size: 10, w: 700, color: C.bad });
      p.fade(1);
      p.line([[24, 142], [44, 142]], C.bad, 2);
      p.text('모든 점을 똑같이 써서 맞춘 선', 50, 146, { size: 10, w: 700, color: C.bad });
      p.line([[24, 158], [44, 158]], C.sem, 1.2, [5, 4]);
      p.text('벗어난 점을 빼고 맞춘 선', 50, 162, { size: 10, w: 600, color: C.sem });
    },

    // report: the example's G written out as its four parts
    gTerms(p, L) {
      p.text('이 예의 G를 풀어 쓴 값 (그림은 크게 과장)', 150, 18, { align: 'center', size: 10, color: C.mute });
      termSquares(p, L, G_TERMS, 70);
      p.fade(ent(L, 1.8, 0.5));
      p.text('측정 좌표가 설계에 대해 틀어져 있던 양', 150, 160, { align: 'center', size: 10.5, w: 700, color: C.err });
      p.fade(1);
    },

    // recap: how much of what the measurement added is left after each step (RMS over the holes, nm)
    peel(p, L) {
      p.text('측정이 보탠 오차 (전체 컨택홀의 RMS, nm)', 150, 16, { align: 'center', size: 10.5, w: 700 });
      const names = [['기록된', '위치'], ['스티칭', '뒤'], ['드리프트', '보정 뒤'], ['아핀', '보정 뒤']];
      const top = 30;
      const base = 118;
      const sc = (base - top) / REMAIN[0];
      REMAIN.forEach((v, i) => {
        const x = 34 + i * 64;
        const k = ent(L, 0.3 + i * 0.45, 0.5);
        const bh = Math.max(1.5, v * sc * k);
        p.rect(x, base - bh, 40, bh, i === 3 ? C.sem : C.err, null, 3);
        p.fade(k);
        p.text(f1(v), x + 20, base - bh - 5, { align: 'center', size: 11.5, w: 700, color: i === 3 ? C.sem : C.text });
        p.fade(1);
        p.text(names[i][0], x + 20, base + 14, { align: 'center', size: 10, color: C.text });
        p.text(names[i][1], x + 20, base + 27, { align: 'center', size: 10, color: C.text });
      });
      p.line([[24, base], [280, base]], C.line, 1);
      // what is left when the drift step is skipped
      p.fade(ent(L, 2.4, 0.5));
      const sy = base - SKIP.rms * sc;
      p.line([[226, sy], [266, sy]], C.bad, 1.4, [4, 3]);
      p.text('드리프트 보정 없이', 222, sy - 16, { align: 'right', size: 9.5, color: C.bad });
      p.text('아핀만 맞추면 ' + f1(SKIP.rms), 222, sy - 3, { align: 'right', size: 9.5, w: 700, color: C.bad });
      p.fade(1);
    },

    // ---------- deep dives ----------
    // denoise: subtracting a background that brightens toward one side
    flatten(p, L) {
      const k = ent(L, 1.2, 1.0);
      const x0 = 20;
      const y0 = 22;
      const w = 260;
      const h = 100;
      plotFrame(p, x0, y0, w, h, '이미지를 가로지르는 위치 →', '밝기');
      const pts = [];
      for (let i = 0; i <= 120; i++) {
        const u = i / 120;
        const per = (u * 6) % 1;
        const holeV = per > 0.4 && per < 0.6 ? -40 : 0;
        const bg = 60 * u * (1 - k);
        pts.push([x0 + u * w, y0 + h - (40 + bg + 30 + holeV) * h / 170]);
      }
      p.line(pts, C.white, 1.4);
      const ty = y0 + h - 85 * h / 170;
      p.line([[x0, ty], [x0 + w, ty]], C.A, 1.2, [5, 4]);
      p.text('임계값', x0 + w - 4, ty - 5, { align: 'right', size: 10.5, w: 700, color: C.A });
      p.text(k < 0.5 ? '배경이 오른쪽으로 밝아짐: 일부 구멍만 임계값 아래' : '배경을 뺀 뒤: 모든 구멍이 임계값 아래', 150, 152, { align: 'center', size: 10.5, w: 700, color: k < 0.5 ? C.bad : C.sem });
    },

    // denoise: the same noisy edge after three methods (illustrative curves)
    denoiseCompare(p, L) {
      const cell = (x, y, label, fn, col) => {
        p.rect(x, y, 136, 62, '#10131A', C.grid, 4);
        const pts = [];
        for (let i = 0; i < 64; i++) pts.push([x + 4 + i * 2.0, y + 52 - fn(i) * 40]);
        p.line(pts, col, 1.4);
        p.text(label, x + 6, y + 13, { size: 10, w: 700, color: col });
      };
      const step = (i) => (i < 32 ? 0.15 : 0.85);
      cell(10, 14, '원본', (i) => step(i) + 0.14 * NZ[i], C.white);
      p.fade(ent(L, 0.4, 0.4));
      cell(154, 14, '중앙값 필터', (i) => step(i) + 0.06 * NZ[i] * (i % 3 ? 1 : 0.4), C.text);
      p.fade(ent(L, 0.9, 0.4));
      cell(10, 86, '비국소 평균 (NLM)', (i) => 0.15 + 0.7 / (1 + Math.exp(-(i - 31.5) / 1.2)) + 0.03 * NZ[i], C.f1);
      p.fade(ent(L, 1.4, 0.4));
      cell(154, 86, 'TV: 경계는 날카롭게', step, C.sem);
      p.fade(1);
      p.text('경계를 가로지르는 밝기 (개념을 보이는 그림)', 150, 164, { align: 'center', size: 9.5, color: C.mute });
    },

    // denoise: upscaling refines the grid the outline is found on
    upscale(p, L) {
      const stair = (cx, cy, r, n, col) => {
        const pu = 2 * r / n;
        for (let j = 0; j < n + 2; j++) {
          for (let i = 0; i < n + 2; i++) {
            const x = cx - r - pu + i * pu;
            const y = cy - r - pu + j * pu;
            if (Math.hypot(x + pu / 2 - cx, y + pu / 2 - cy) < r) p.rect(x + 0.3, y + 0.3, pu - 0.6, pu - 0.6, col);
          }
        }
        p.ring(cx, cy, r, C.sem, 1.2, 0.9);
      };
      stair(78, 74, 44, 6, '#5D57A6');
      p.text('원래 픽셀', 78, 142, { align: 'center', size: 10.5, w: 700 });
      p.fade(ent(L, 0.8, 0.5));
      p.arrow(132, 74, 160, 74, C.faint, 1.2, 5);
      stair(214, 74, 44, 24, '#5D57A6');
      p.text('4배로 키운 뒤', 214, 142, { align: 'center', size: 10.5, w: 700 });
      p.fade(ent(L, 1.6, 0.5));
      p.text('초록 선: 실제 경계 · 보라: 임계값으로 골라낸 픽셀', 150, 162, { align: 'center', size: 10, color: C.text });
      p.fade(1);
    },

    // edge: the direction across the edge, and the brightness read along it
    normals(p, L) {
      const cx = 110;
      const cy = 150;
      const R = 110;
      const pts = [];
      for (let i = -9; i <= 9; i++) {
        const a = -Math.PI / 2 + i * 0.075;
        pts.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
      }
      pts.forEach((q, i) => p.dot(q[0], q[1], i === 9 ? 4 : 2.6, i >= 6 && i <= 12 ? C.A : C.faint));
      const c = pts[9];
      p.fade(ent(L, 0.4, 0.5));
      p.line([[pts[5][0], pts[5][1]], [pts[13][0], pts[13][1]]], C.f1, 1.3);
      p.text('경계의 방향', pts[13][0] + 6, pts[13][1] + 4, { size: 10, w: 600, color: C.f1 });
      p.fade(ent(L, 1.0, 0.5));
      p.line([[c[0], c[1] + 30], [c[0], c[1] - 30]], C.white, 1.6);
      p.arrow(c[0], c[1], c[0], c[1] - 32, C.white, 1.6, 6);
      for (let k = -5; k <= 5; k++) p.dot(c[0], c[1] - k * 6, 1.6, C.hot);
      p.text('수직 방향으로 밝기를 읽음', c[0] + 10, c[1] - 26, { size: 10.5, w: 700 });
      p.text('안쪽 5픽셀 ~ 바깥쪽 5픽셀', c[0] + 10, c[1] - 11, { size: 10, color: C.mute });
      p.fade(1);
      p.text('임계값으로 골라낸 경계', cx - R * 0.86, cy - R * 0.5, { size: 10, color: C.mute });
    },

    // edge: the default mid-level rule (stage 0) and the rules for images without a bright band (stage 1)
    edgeRules(p, L) {
      const x0 = 24;
      const y0 = 20;
      const w = 254;
      const h = 108;
      plotFrame(p, x0, y0, w, h, '구멍 바깥쪽 →', '밝기');
      const X = (u) => x0 + (u + 5) / 10 * w;
      const Y = (v) => y0 + h - (v - 20) / 220 * h;
      if (L.beat === 0) {
        p.line(Array.from({ length: 41 }, (_, i) => [X(-5 + i / 4), Y(profileAt(-5 + i / 4))]), C.white, 1.6);
        p.line([[x0, Y(46)], [x0 + w, Y(46)]], C.hot, 1, [4, 3]);
        p.line([[x0, Y(212)], [x0 + w, Y(212)]], C.hot, 1, [4, 3]);
        p.text('구멍 안의 밝기', x0 + 4, Y(46) - 4, { size: 10, color: C.hot });
        p.text('밝은 띠의 밝기', x0 + w - 4, Y(212) - 4, { align: 'right', size: 10, color: C.hot });
        p.fade(ent(L, 0.5, 0.5));
        p.line([[x0, Y(129)], [x0 + w, Y(129)]], C.A, 1.3);
        let u = -3;
        while (u < 0 && profileAt(u) < 129) u += 0.01;
        p.dot(X(u), Y(129), 4, C.sem);
        p.text('중간 밝기를 지나는 지점 = 경계', X(u) + 8, Y(129) + 14, { size: 10.5, w: 700, color: C.sem });
        p.fade(1);
        p.text('픽셀 사이의 위치는 두 픽셀의 밝기를 직선으로 이어 구합니다', 150, 160, { align: 'center', size: 10, color: C.mute });
        return;
      }
      // a rise without a rim, with noise: the steepest point wanders, the one threshold does not
      const step = (u) => 50 + 140 / (1 + Math.exp(-u / 0.9));
      p.line(Array.from({ length: 41 }, (_, i) => [X(-5 + i / 4), Y(step(-5 + i / 4) + 9 * NZ[i + 3])]), C.white, 1.6);
      p.fade(ent(L, 0.4, 0.5));
      p.line([[x0, Y(110)], [x0 + w, Y(110)]], C.A, 1.3);
      p.dot(X(-0.25), Y(110), 4, C.sem);
      p.text('이미지 전체의 임계값을 지나는 지점', X(-0.25) + 8, Y(110) + 15, { size: 10, w: 700, color: C.sem });
      p.fade(ent(L, 1.2, 0.5));
      [-1.3, 0.4, 1.1].forEach((u) => p.ring(X(u), Y(step(u)), 5, C.bad, 1.2));
      p.text('가장 가파른 지점: 잡음에 따라 달라짐', X(1.1) + 8, Y(step(1.1)) - 8, { align: 'right', size: 10, w: 600, color: C.bad });
      p.fade(1);
      p.text('밝은 띠가 없는 이미지', 150, 160, { align: 'center', size: 10, color: C.mute });
    },

    // contours: closed and open contours, each point facing out of its region
    contourTypes(p, L) {
      p.rect(40, 16, 150, 130, '#3C434F', C.line, 2);
      p.ctx.save();
      p.ctx.beginPath();
      p.ctx.rect(40, 16, 150, 130);
      p.ctx.clip();
      p.ring(90, 60, 18, C.hot, 2);
      p.poly([[120, 96], [168, 96], [168, 110], [136, 110], [136, 132], [120, 132]], null, C.hot);
      // an open contour where the frame cuts a region
      p.ring(192, 50, 22, C.A, 2);
      p.ctx.restore();
      p.fade(ent(L, 0.6, 0.5));
      [0, 1, 2, 3, 4, 5].forEach((i) => {
        const a = i * Math.PI / 3;
        p.arrow(90 + 18 * Math.cos(a), 60 + 18 * Math.sin(a), 90 + 30 * Math.cos(a), 60 + 30 * Math.sin(a), C.white, 1, 4);
      });
      p.fade(1);
      p.text('닫힌 윤곽선', 200, 100, { size: 10.5, w: 700, color: C.hot });
      p.text('열린 윤곽선', 200, 36, { size: 10.5, w: 700, color: C.A });
      p.text('(가장자리에서 끊김)', 200, 51, { size: 10, color: C.mute });
      p.text('화살표: 경계가 향하는 쪽 (영역의 바깥)', 40, 162, { size: 10, color: C.mute });
    },

    // contours: distances only between edges facing the same way (8 sectors of 45°)
    chamfer(p, L) {
      const cx = 52;
      const cy = 74;
      const SECT = ['#FF9BCB', '#F2C265', '#7FE0B0', '#8FD3FF', '#A99BFF', '#FF8A5C', '#E6F07A', '#6CC8FF'];
      SECT.forEach((c, i) => {
        const a0 = i * Math.PI / 4 - Math.PI / 8;
        p.poly([[cx, cy], [cx + 34 * Math.cos(a0), cy + 34 * Math.sin(a0)], [cx + 34 * Math.cos(a0 + Math.PI / 4), cy + 34 * Math.sin(a0 + Math.PI / 4)]], c + '88', null);
      });
      p.text('경계가 향하는 쪽을', cx, 126, { align: 'center', size: 10, w: 600 });
      p.text('8방향으로 구분', cx, 140, { align: 'center', size: 10, w: 600 });
      // two edges of a feature seen in two images, slightly apart
      const ex = 140;
      p.line([[ex, 30], [ex, 120]], SECT[0], 2.2);
      p.line([[ex + 70, 30], [ex + 70, 120]], SECT[4], 2.2);
      p.fade(ent(L, 0.4, 0.5));
      p.line([[ex + 9, 34], [ex + 9, 124]], SECT[0], 2.2, [4, 3]);
      p.line([[ex + 79, 34], [ex + 79, 124]], SECT[4], 2.2, [4, 3]);
      p.fade(ent(L, 1.0, 0.6));
      [50, 75, 100].forEach((y) => {
        p.line([[ex, y], [ex + 9, y]], C.white, 1.2);
        p.line([[ex + 70, y], [ex + 79, y]], C.white, 1.2);
      });
      p.text('같은 쪽을 향한 경계끼리만 거리를 잽니다', 190, 146, { align: 'center', size: 10.5, w: 700, color: C.white });
      p.fade(1);
      p.text('실선: 이미지 1 · 점선: 이미지 2', 190, 22, { align: 'center', size: 10, color: C.mute });
    },

    // slip: below half a pitch the nearest point is the same hole, above it the neighbour
    periodTrap(p, L) {
      const P = 52;
      const row = (y, off, label, ok) => {
        for (let i = 0; i < 5; i++) p.dot(30 + i * P, y, 5, C.pink);
        for (let i = 0; i < 5; i++) {
          const x = 30 + i * P + off;
          if (x > 290) continue;
          p.dot(x, y + 22, 5, C.amber);
          const near = Math.abs(off) < P / 2 ? 30 + i * P : 30 + (i + 1) * P;
          if (near < 290) p.line([[x, y + 17], [near, y + 5]], ok ? C.sem : C.bad, 1.3);
        }
        p.text(label, 8, y - 12, { size: 10.5, w: 700, color: ok ? C.sem : C.bad });
      };
      row(32, 0.3 * P, '어긋남 < 피치의 절반: 같은 컨택홀과 짝', true);
      p.fade(ent(L, 0.8, 0.5));
      row(108, 0.62 * P, '어긋남 > 피치의 절반: 옆 컨택홀과 짝', false);
      p.fade(1);
      p.dot(196, 162, 4, C.pink);
      p.text('이미지 6', 204, 166, { size: 10, color: C.pink });
      p.dot(250, 162, 4, C.amber);
      p.text('이미지 11', 258, 166, { size: 10, color: C.amber });
    },

    // slip: an image's candidate shifts, judged by how many of the expected holes pair (illustrative shares)
    candidates(p, L) {
      const rows = [['한 칸 왼쪽', 0.81], ['이동 없음 (기록된 위치)', 1.0], ['한 칸 오른쪽', 0.78]];
      p.text('후보 이동량마다, 이웃 이미지들과 짝지어진 컨택홀의 비율', 150, 18, { align: 'center', size: 10, w: 600 });
      rows.forEach((r, i) => {
        const y = 34 + i * 34;
        const k = ent(L, 0.3 + i * 0.3, 0.6);
        p.text(r[0], 14, y + 15, { size: 10.5, w: 600, color: i === 1 ? C.A : C.text });
        p.rect(150, y + 4, 120, 14, '#10131A', C.grid, 3);
        p.rect(150, y + 4, 120 * r[1] * k, 14, i === 1 ? C.sem : C.faint, null, 3);
        p.text(Math.round(r[1] * 100 * k) + '%', 276, y + 15, { size: 10, w: 700, color: C.text });
      });
      p.fade(ent(L, 1.6, 0.5));
      p.text('가장 잘 맞는 이동량을 고릅니다 (비율은 예)', 150, 150, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.fade(1);
    },

    // models: what each image model solves for
    tileModels(p, L) {
      const items = [['평행 이동', '값 2개', (x, y) => [x + 6, y - 5]], ['이동 + 회전', '값 3개', (x, y) => [x * Math.cos(0.15) - y * Math.sin(0.15) + 4, x * Math.sin(0.15) + y * Math.cos(0.15)]],
        ['아핀 변환', '값 6개', (x, y) => [x * 1.12 + 0.2 * y, y * 0.92]]];
      items.forEach((it, i) => {
        const cx = 54 + i * 96;
        const cy = 62;
        const sq = [[-26, -26], [26, -26], [26, 26], [-26, 26]];
        p.poly(sq.map((q) => [cx + q[0], cy + q[1]]), null, C.faint);
        p.fade(ent(L, 0.3 + i * 0.35, 0.5));
        p.poly(sq.map((q) => { const r = it[2](q[0], q[1]); return [cx + r[0], cy + r[1]]; }), i % 2 ? 'rgba(255,155,203,0.15)' : 'rgba(242,194,101,0.15)', i % 2 ? C.pink : C.amber);
        p.text(it[0], cx, 118, { align: 'center', size: 11, w: 700 });
        p.text('이미지마다 ' + it[1], cx, 134, { align: 'center', size: 10, color: C.mute });
        p.fade(1);
      });
      p.text('기본 설정', 54, 154, { align: 'center', size: 10.5, w: 700, color: C.sem });
    },

    // models: a small scale shared by every image adds up along a long stripe (illustrative)
    bending(p, L) {
      const n = 12;
      const x0 = 30;
      const k = ent(L, 0.4, 1.2);
      for (let i = 0; i < n; i++) {
        const y = 146 - i * 11.5;
        const off = k * 0.9 * i * i * 0.18;
        p.rect(x0 + off, y - 10, 22, 10, i % 2 ? 'rgba(255,155,203,0.2)' : 'rgba(242,194,101,0.2)', i % 2 ? C.pink : C.amber, 1);
      }
      p.line([[x0 + 11, 146], [x0 + 11, 10]], C.faint, 1, [3, 3]);
      p.text('긴 스트라이프 하나', x0 - 8, 164, { size: 10, color: C.mute });
      p.fade(ent(L, 1.4, 0.5));
      p.text('이미지마다 아핀 변환을 구하면', 130, 54, { size: 10.5, w: 600 });
      p.text('공통인 작은 왜곡이 이웃에서', 130, 71, { size: 10.5, w: 600 });
      p.text('이웃으로 전해지며 쌓입니다', 130, 88, { size: 10.5, w: 700, color: C.bad });
      p.text('(개념을 보이는 그림)', 130, 112, { size: 10, color: C.mute });
      p.fade(1);
    },

    // intrafield: the shapes of distortion an electron-optical column makes
    distortion(p, L) {
      const grid = (cx, cy, fn, label, k) => {
        p.fade(k);
        for (let i = -2; i <= 2; i++) {
          const a = [];
          const b = [];
          for (let j = -2; j <= 2; j += 0.25) {
            a.push(fn(i / 2, j / 2));
            b.push(fn(j / 2, i / 2));
          }
          p.line(a.map((q) => [cx + q[0] * 36, cy - q[1] * 36]), C.f1, 1);
          p.line(b.map((q) => [cx + q[0] * 36, cy - q[1] * 36]), C.f1, 1);
        }
        p.text(label, cx, 132, { align: 'center', size: 11, w: 700 });
      };
      grid(52, 70, (u, v) => { const q = 1 - 0.12 * (u * u + v * v); return [u * q, v * q]; }, '술통형', 1);
      grid(150, 70, (u, v) => { const q = 1 + 0.12 * (u * u + v * v); return [u * q, v * q]; }, '실패형', ent(L, 0.4, 0.5));
      grid(248, 70, (u, v) => { const a = 0.22 * (u * u + v * v); return [u * Math.cos(a) - v * Math.sin(a), u * Math.sin(a) + v * Math.cos(a)]; }, '나선형', ent(L, 0.8, 0.5));
      p.fade(1);
      p.text('이미지 한 장 안의 좌표가 휘는 모양 (크게 과장)', 150, 158, { align: 'center', size: 10, color: C.mute });
    },

    // intrafield: the polynomial terms of orders 2 and 3
    polyTerms(p, L) {
      const t0 = ['1', 'u', 'v'];
      const t2 = ['u²', 'uv', 'v²'];
      const t3 = ['u³', 'u²v', 'uv²', 'v³'];
      p.text('0·1차', 16, 34, { size: 10, color: C.mute });
      t0.forEach((s, i) => {
        p.rect(64 + i * 42, 20, 36, 22, '#161A22', C.grid, 4);
        p.text(s, 82 + i * 42, 35, { align: 'center', size: 11.5, w: 700, color: C.faint });
      });
      p.text('이미지마다의 이동과', 196, 28, { size: 9.5, color: C.mute });
      p.text('아핀 변환이 맡음', 196, 41, { size: 9.5, color: C.mute });
      p.fade(ent(L, 0.4, 0.5));
      p.text('2차', 16, 72, { size: 10, w: 700, color: C.A });
      t2.forEach((s, i) => box(p, 64 + i * 42, 58, 36, 22, s, { edge: C.A, color: C.white }));
      p.fade(ent(L, 0.9, 0.5));
      p.text('3차', 16, 110, { size: 10, w: 700, color: C.A });
      t3.forEach((s, i) => box(p, 64 + i * 42, 96, 36, 22, s, { edge: C.A, color: C.white }));
      p.fade(ent(L, 1.5, 0.5));
      p.text('항 7개 × 방향 2개(x, y) = 계수 14개', 150, 148, { align: 'center', size: 11, w: 700, color: C.A });
      p.text('u, v: 이미지 중심에서 잰 위치', 150, 164, { align: 'center', size: 10, color: C.mute });
      p.fade(1);
    },

    // iters: samples needed for 99.9 % against the inlier ratio, and where this example stopped
    iterCurve(p, L) {
      const x0 = 46;
      const y0 = 16;
      const w = 234;
      const h = 112;
      plotFrame(p, x0, y0, w, h, '정상인 컨택홀의 비율 w →', '필요한 표본 수 N');
      const N = (w2) => Math.log(1 - 0.999) / Math.log(1 - w2 * w2 * w2);
      const X = (w2) => x0 + (w2 - 0.05) / 0.93 * w;
      const Y = (n) => y0 + h - Math.log10(Math.max(1, n)) / 4 * h;
      [1, 10, 100, 1000, 10000].forEach((n, i) => {
        p.line([[x0, Y(n)], [x0 + w, Y(n)]], C.grid, 1);
        p.text(comma(n), x0 - 4, Y(n) + 3, { align: 'right', size: 9.5, color: C.mute });
        if (i === 4) p.text('상한', x0 + w - 4, Y(n) + 12, { align: 'right', size: 9.5, color: C.mute });
      });
      const pts = [];
      for (let i = 0; i <= 60; i++) {
        const w2 = 0.08 + i * 0.0145;
        pts.push([X(w2), Y(Math.min(10000, N(w2)))]);
      }
      p.line(pts, C.f1, 1.8);
      [[0.9, 6], [0.5, 52], [0.1, 6905]].forEach((q, i) => {
        p.fade(ent(L, 0.4 + i * 0.3, 0.4));
        p.dot(X(q[0]), Y(q[1]), 3.4, C.white);
        p.text(comma(q[1]) + '번', X(q[0]) + 6, Y(q[1]) - 5, { size: 10, w: 700 });
      });
      const last = ITERS[BEST];
      const wr = last.n / CON.length;
      p.fade(ent(L, 1.4, 0.5));
      p.dot(X(wr), Y(last.need), 4, C.A);
      p.text('이 예: w ' + wr.toFixed(2) + ' → ' + last.need + '번', X(wr) - 4, Y(last.need) - 9, { align: 'right', size: 10, w: 700, color: C.A });
      p.fade(1);
    },

    // iters: a good sample and one the area test rejects
    degenerate(p, L) {
      p.poly([[30, 120], [90, 40], [140, 124]], 'rgba(127,224,176,0.12)', C.sem);
      [[30, 120], [90, 40], [140, 124]].forEach((q) => p.dot(q[0], q[1], 4, C.sem));
      checkMark(p, 60, 148, 7, C.sem);
      p.text('쓸 수 있는 표본', 74, 152, { size: 10.5, w: 700, color: C.sem });
      p.fade(ent(L, 0.5, 0.5));
      const bad = [[170, 96], [222, 88], [282, 80]];
      p.poly(bad, 'rgba(255,107,107,0.12)', C.bad);
      bad.forEach((q) => p.dot(q[0], q[1], 4, C.bad));
      crossMark(p, 184, 146, 6, C.bad);
      p.text('거의 일직선: 버림', 198, 150, { size: 10.5, w: 700, color: C.bad });
      p.fade(ent(L, 1.2, 0.5));
      p.text('세 점이 이루는 삼각형이 너무 납작하면 변환이 불안정합니다', 150, 22, { align: 'center', size: 10, w: 600, color: C.text });
      p.fade(1);
    },

    // window: overlapping windows along y; each hole takes the window whose centre is nearest
    movingWindow(p, L) {
      const x0 = 70;
      const w = 110;
      const y0 = 14;
      const h = 140;
      p.rect(x0, y0, w, h, '#10131A', C.grid, 3);
      for (let j = 0; j < 12; j++) for (let i = 0; i < 6; i++) p.dot(x0 + 10 + i * 18, y0 + 8 + j * 11.6, 2.2, C.faint);
      const step = 22;
      const win = 50;
      const k = (L.st * 0.6) % 4;
      for (let i = 0; i < 5; i++) {
        const cy = y0 + h - 25 - i * step;
        const on = Math.floor(k) === i % 4;
        p.rect(x0 - 6 - i * 4, cy - win / 2, w + 12 + i * 8, win, on ? 'rgba(143,211,255,0.12)' : null, on ? C.f1 : 'rgba(143,211,255,0.25)', 2);
      }
      p.text('창', 196, 36, { size: 11, w: 700, color: C.f1 });
      p.text('창마다 그 안의', 196, 66, { size: 10.5, w: 600 });
      p.text('모든 컨택홀로', 196, 81, { size: 10.5, w: 600 });
      p.text('아핀 변환을 구함', 196, 96, { size: 10.5, w: 600 });
      p.text('컨택홀에는 가장', 196, 122, { size: 10.5, w: 600, color: C.A });
      p.text('가까운 창을 적용', 196, 137, { size: 10.5, w: 600, color: C.A });
      p.text('y ↑', 44, 24, { size: 10.5, color: C.mute });
    },

    // views: three ways to measure a profile's range (illustrative profile)
    ramp(p, L) {
      const x0 = 24;
      const y0 = 20;
      const w = 250;
      const h = 106;
      plotFrame(p, x0, y0, w, h, 'y →', '행 평균');
      const v = (u) => 0.5 * Math.sin(u * 2.4) + 0.9 * u + 0.08 * Math.sin(u * 23);
      const X = (u) => x0 + 6 + u / 2.2 * (w - 12);
      const Y = (q) => y0 + h - 14 - (q + 0.4) * 34;
      const pts = [];
      for (let i = 0; i <= 88; i++) pts.push([X(i / 40), Y(v(i / 40))]);
      p.line(pts, C.A, 1.6);
      p.fade(ent(L, 0.4, 0.5));
      p.line([[x0 + w - 14, Y(-0.25)], [x0 + w - 14, Y(1.97)]], C.white, 1.2);
      p.text('전체 범위', x0 + w - 18, Y(1.97) - 2, { align: 'right', size: 10.5, w: 700 });
      p.fade(ent(L, 1.0, 0.5));
      p.line([[X(0.7), Y(v(0.7))], [X(0.7), Y(v(1.9))]], C.sem, 1.2, [3, 3]);
      p.line([[X(0.7), Y(v(1.9))], [X(1.9), Y(v(1.9))]], C.sem, 1.2, [3, 3]);
      p.text('가장 크게 변하는 구간', X(0.72) + 4, Y(v(1.2)) + 18, { size: 10.5, w: 700, color: C.sem });
      p.fade(1);
      p.text('개념을 보이는 그림입니다', 150, 160, { align: 'center', size: 10, color: C.mute });
    },

    // views: the amplitude spectrum of a row profile (Lomb–Scargle; illustrative)
    spectrum(p, L) {
      const x0 = 30;
      const y0 = 18;
      const w = 250;
      const h = 110;
      plotFrame(p, x0, y0, w, h, '주파수 (주기의 역수) →', '진폭');
      const pts = [];
      for (let i = 0; i <= 100; i++) {
        const f = i / 100;
        const a = 0.18 + 0.12 * Math.abs(Math.sin(f * 37)) + 0.75 * Math.exp(-Math.pow((f - 0.62) / 0.025, 2));
        pts.push([x0 + f * w, y0 + h - a * (h - 10)]);
      }
      p.line(pts, C.f1, 1.5);
      p.fade(ent(L, 0.6, 0.5));
      const px = x0 + 0.62 * w;
      p.ring(px, y0 + h - 0.93 * (h - 10), 6, C.A, 1.5);
      p.text('봉우리: 이 주기로 반복되는 신호', px - 10, y0 + 14, { align: 'right', size: 10.5, w: 700, color: C.A });
      p.fade(1);
      p.text('개념을 보이는 그림입니다', 150, 160, { align: 'center', size: 10, color: C.mute });
    }
  };
