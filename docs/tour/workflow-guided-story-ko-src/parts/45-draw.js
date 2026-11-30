  const lerp = (a, b, t) => a + (b - a) * t;
  // Entrance of something t0 s after the beat starts, over d s (0 → 1, then holds).
  const ent = (L, t0, d) => smooth(clamp01((L.st - t0) / (d || 0.6)));
  const box = (p, x, y, w, h, label, o) => {
    o = o || {};
    p.rect(x, y, w, h, o.fill || C.body, o.edge || C.line, 5);
    if (label) p.text(label, x + w / 2, y + h / 2 + 4, { align: 'center', size: o.size || 11, w: o.w || 600, color: o.color || C.text });
  };
  // A number as the close-ups write it, with a true minus sign.
  const dec = (x, n) => x.toFixed(n == null ? 1 : n).replace('-', '−');
  const textW = (p, s, size, w) => { p.ctx.font = (w || 500) + ' ' + size + 'px ' + FONT; return p.ctx.measureText(s).width; };
  const checkMark = (p, x, y, s, color) => p.line([[x - s, y], [x - s * 0.3, y + s * 0.7], [x + s, y - s * 0.8]], color, 2);
  const crossMark = (p, x, y, s, color) => { p.line([[x - s, y - s], [x + s, y + s]], color, 2); p.line([[x - s, y + s], [x + s, y - s]], color, 2); };
  // A plot frame: the box, a zero line and the axis names.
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
  // distinct pairs of images that share holes: the overlaps the stitching solves for
  const TILE_PAIRS = new Set(TIES.map((t) => OBS[t[0]].t + '-' + OBS[t[1]].t)).size;

  // Close-ups shown in the note for what the 3D model cannot show by itself: a ratio, a profile, a
  // formula, a comparison. Each is drawn every frame from lm.live() (the same instant as the 3D view);
  // L.beat is the stage the beat asks for.
  const DRAW = {
    // intro: one image's field against one hole's error (the error drawn far larger than to scale)
    scaleGap(p, L) {
      const x0 = 14;
      const y0 = 34;
      const s = 104;
      p.text('사진 한 장의 시야 2.88 µm', x0, y0 - 10, { size: 10.5, w: 600 });
      p.rect(x0, y0, s, s, '#4A515E', C.line, 2);
      for (let j = 0; j < 7; j++) for (let i = 0; i < 7; i++) hole(p, x0 + 9 + i * 14.4, y0 + 9 + j * 14.4, 3.6);
      const hx = x0 + 9 + 4 * 14.4;
      const hy = y0 + 9 + 2 * 14.4;
      const zx = 222;
      const zy = 88;
      const zr = 52;
      p.fade(ent(L, 0.3, 0.6));
      p.ring(hx, hy, 7, C.A, 1.3);
      p.line([[hx + 6, hy - 3], [zx - zr * 0.88, zy - zr * 0.48]], C.A, 0.8, [3, 3]);
      p.line([[hx + 6, hy + 3], [zx - zr * 0.88, zy + zr * 0.48]], C.A, 0.8, [3, 3]);
      p.clipCircle(zx, zy, zr);
      p.rect(zx - zr, zy - zr, 2 * zr, 2 * zr, '#4A515E');
      hole(p, zx + 7, zy - 5, 28);
      p.poly(octPts(zx, zy, 30), null, C.des);
      p.unclip();
      p.ring(zx, zy, zr, C.A, 1.4);
      p.fade(ent(L, 0.9, 0.5));
      p.arrow(zx, zy, zx + 7, zy - 5, C.A, 1.6, 5);
      p.text('설계', zx - 44, zy + 40, { size: 10, color: C.des, w: 600 });
      p.text('실제 구멍', zx + 4, zy + 40, { size: 10, w: 600 });
      p.fade(ent(L, 1.4, 0.5));
      p.text('오차 1 nm = 시야의 약 0.03%', 150, 162, { align: 'center', size: 11, w: 700, color: C.A });
      p.fade(1);
    },

    // acquire: the pixel size, the field over the width loaded
    pixelSize(p, L) {
      [[2048, 16, '1.40625 nm'], [1024, 8, '2.8125 nm']].forEach((q, k) => {
        const x = 22 + k * 146;
        const y = 30;
        const s = 96;
        p.fade(ent(L, 0.2 + k * 0.6, 0.5));
        p.rect(x, y, s, s, '#3C434F', C.line, 2);
        for (let i = 1; i < q[1]; i++) {
          p.line([[x + i * s / q[1], y], [x + i * s / q[1], y + s]], 'rgba(255,255,255,0.13)', 0.6);
          p.line([[x, y + i * s / q[1]], [x + s, y + i * s / q[1]]], 'rgba(255,255,255,0.13)', 0.6);
        }
        p.rect(x, y, s / q[1], s / q[1], C.A);
        p.text(q[0] + ' × ' + q[0] + ' 픽셀', x + s / 2, y + s + 15, { align: 'center', size: 10.5, w: 600 });
        p.text('2.88 µm ÷ ' + q[0] + ' = ' + q[2], x + s / 2, y + s + 31, { align: 'center', size: 10.5, w: 700, color: C.A });
      });
      p.fade(1);
      p.text('그림의 격자는 실제 픽셀보다 훨씬 성깁니다', 150, 18, { align: 'center', size: 9.5, color: C.mute });
    },

    // acquire: three files that belong to one image, tied by its number
    files(p, L) {
      const rows = [['사진', '…6.jpg', C.white], ['메타데이터 CSV', '사진 6의 위치 X, Y', C.amber], ['ContourCAD 폴더', 'SA…6.oas', C.des]];
      rows.forEach((r, i) => {
        const y = 14 + i * 34;
        p.fade(ent(L, 0.2 + i * 0.35, 0.4));
        box(p, 12, y, 158, 26, null, { fill: '#161A22' });
        p.text(r[0], 20, y + 17, { size: 10, color: C.mute });
        p.text(r[1], 162, y + 17, { align: 'right', size: 11, w: 700, color: r[2] });
      });
      p.fade(ent(L, 1.4, 0.5));
      p.text('번호 6으로 짝', 236, 52, { align: 'center', size: 11, w: 700, color: C.A });
      p.line([[172, 27], [200, 27], [200, 95], [172, 95]], C.A, 1.2, [3, 3]);
      p.line([[172, 61], [200, 61]], C.A, 1.2, [3, 3]);
      // the OASIS file's frame: its origin is the image centre
      p.fade(ent(L, 2.0, 0.5));
      const x = 200;
      const y = 112;
      p.rect(x, y, 84, 52, '#10131A', C.des, 3);
      p.line([[x + 42, y + 6], [x + 42, y + 46]], C.des, 0.8);
      p.line([[x + 8, y + 26], [x + 76, y + 26]], C.des, 0.8);
      p.dot(x + 42, y + 26, 2.5, C.A);
      p.text('원점 = 사진 중심', x - 6, y + 30, { align: 'right', size: 10.5, w: 600, color: C.A });
      p.fade(1);
    },

    // detect: the brightness histogram and the threshold that splits it
    otsu(p, L) {
      const x0 = 20;
      const y0 = 26;
      const w = 260;
      const h = 104;
      plotFrame(p,x0, y0, w, h, '밝기 →', '픽셀 수');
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
      p.text('오츠 문턱값', tx + 4, y0 + 12, { size: 10.5, w: 700, color: C.A });
      p.text('구멍 안', x0 + w * 0.18, y0 + h + 15, { align: 'center', size: 10, color: C.hot });
      p.text('배경', x0 + w * 0.42, y0 + h + 15, { align: 'center', size: 10, color: C.mute });
      p.text('밝은 띠', x0 + w * 0.82, y0 + h + 15, { align: 'center', size: 10, color: C.mute });
      p.fade(1);
    },

    // detect: the profile along one normal and the mid-level crossing
    edgeProfile(p, L) {
      const x0 = 26;
      const y0 = 20;
      const w = 252;
      const h = 112;
      plotFrame(p,x0, y0, w, h, '바깥쪽 →', '밝기');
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
      p.text('구멍 안의 중앙값', x0 + 4, Y(lo) - 4, { size: 9.5, color: C.hot });
      p.text('밝은 띠의 중앙값', x0 + w - 4, Y(hi) - 4, { align: 'right', size: 9.5, color: C.hot });
      p.fade(ent(L, 1.6, 0.6));
      const mid = (lo + hi) / 2;
      p.line([[x0, Y(mid)], [x0 + w, Y(mid)]], C.A, 1.3);
      // the crossing on the rising side
      let u = -3;
      while (u < 0 && profileAt(u) < mid) u += 0.01;
      p.dot(X(u), Y(mid), 4, C.sem);
      p.text('경계', X(u) - 6, Y(mid) + 16, { align: 'right', size: 11, w: 700, color: C.sem });
      p.text('한가운데', x0 + w - 4, Y(mid) + 13, { align: 'right', size: 9.5, color: C.A });
      p.fade(1);
      p.text('−5 픽셀', x0, y0 + h + 12, { size: 9.5, color: C.mute });
    },

    // overlap: from the pixel frame to the image frame in nm, then to the mask
    frames(p, L) {
      const panel = (x, label, sub, yUp, k) => {
        p.fade(k);
        p.rect(x, 30, 84, 84, '#3C434F', C.line, 2);
        const ox = yUp ? x + 42 : x + 4;
        const oy = yUp ? 72 : 34;
        p.arrow(ox, oy, ox + 34, oy, C.A, 1.4, 5);
        p.arrow(ox, oy, ox, yUp ? oy - 34 : oy + 34, C.A, 1.4, 5);
        p.dot(ox, oy, 2.4, C.white);
        p.text('x', ox + 36, oy + 4, { size: 10, w: 700, color: C.A });
        p.text('y', ox + 4, yUp ? oy - 32 : oy + 38, { size: 10, w: 700, color: C.A });
        p.text(label, x + 42, 22, { align: 'center', size: 10.5, w: 700 });
        p.text(sub, x + 42, 128, { align: 'center', size: 9.5, color: C.mute });
      };
      panel(14, '픽셀 좌표', '왼쪽 위 픽셀 중심, y 아래', false, 1);
      p.fade(ent(L, 0.5, 0.4));
      p.arrow(104, 72, 122, 72, C.faint, 1.2, 5);
      panel(126, '사진 좌표 (nm)', '사진 중심, y 위', true, ent(L, 0.5, 0.4));
      p.fade(ent(L, 1.2, 0.4));
      p.arrow(216, 72, 232, 72, C.faint, 1.2, 5);
      p.text('+ 찍은', 262, 66, { align: 'center', size: 10.5, w: 700, color: C.amber });
      p.text('위치', 262, 81, { align: 'center', size: 10.5, w: 700, color: C.amber });
      p.fade(ent(L, 1.8, 0.5));
      p.text('x = (x픽셀 − 중심) × 픽셀 크기,  y = −(y픽셀 − 중심) × 픽셀 크기', 150, 158, { align: 'center', size: 9.5, color: C.text });
      p.fade(1);
    },

    // overlap: mutual nearest neighbours within a gate
    mnn(p, L) {
      p.rect(10, 18, 280, 112, '#10131A', C.grid, 4);
      p.text('겹침 영역', 18, 32, { size: 10, color: C.mute });
      const A = [[50, 60], [110, 58], [170, 62], [230, 59], [80, 104], [140, 102], [200, 106]];
      const B = [[58, 66], [117, 52], [178, 67], [240, 66], [86, 97], [146, 108]];
      const k = ent(L, 0.6, 0.8);
      A.forEach((a, i) => {
        if (i < B.length) p.line([a, B[i]], C.white, 1.2, null, k);
      });
      A.forEach((a) => p.dot(a[0], a[1], 4, C.amber));
      B.forEach((b) => p.dot(b[0], b[1], 4, C.pink));
      p.fade(ent(L, 1.6, 0.5));
      p.ring(200, 106, 16, C.faint, 1, 1, [3, 3]);
      p.text('거리 상한 안에 짝이 없음', 200, 146, { align: 'center', size: 10, color: C.mute });
      p.line([[200, 122], [200, 136]], C.faint, 0.8);
      p.fade(1);
      p.dot(26, 158, 4, C.amber);
      p.text('사진 6', 34, 162, { size: 10, w: 600, color: C.amber });
      p.dot(90, 158, 4, C.pink);
      p.text('사진 11', 98, 162, { size: 10, w: 600, color: C.pink });
      p.line([[160, 158], [180, 158]], C.white, 1.2);
      p.text('서로 가장 가까운 짝', 186, 162, { size: 10, w: 600 });
    },

    // stitch: one equation per overlap, one unknown shift per image
    tieEq(p, L) {
      const xs = [30, 110, 190];
      ['t₁', 't₂', 't₃'].forEach((s, i) => {
        p.rect(xs[i], 24, 70, 50, i % 2 ? 'rgba(255,155,203,0.12)' : 'rgba(242,194,101,0.12)', i % 2 ? C.pink : C.amber, 3);
        p.text(s, xs[i] + 35, 56, { align: 'center', size: 15, w: 700, color: C.white });
      });
      p.fade(ent(L, 0.5, 0.5));
      p.text('t₂ − t₁ = d₁₂', 85, 96, { align: 'center', size: 12, w: 700, color: C.A });
      p.text('t₃ − t₂ = d₂₃', 205, 96, { align: 'center', size: 12, w: 700, color: C.A });
      p.fade(ent(L, 1.3, 0.5));
      p.text('이 예: 겹침 ' + TILE_PAIRS + '개 → 식 ' + TILE_PAIRS + '개, 사진 ' + TILES.length + '장 → 미지수 ' + TILES.length + '개', 150, 126, { align: 'center', size: 10.5, w: 600 });
      p.text('(x와 y 각각)', 150, 141, { align: 'center', size: 9.5, color: C.mute });
      p.fade(ent(L, 2.0, 0.5));
      p.text('어긋남의 제곱합이 가장 작은 t를 한 번에', 150, 162, { align: 'center', size: 11, w: 700, color: C.sem });
      p.fade(1);
    },

    // design: trapezoids merged into one shape, and its area centroid
    fractures(p, L) {
      const S = L.S;
      const cx = 104;
      const cy = 86;
      const R = 58;
      const c22 = Math.cos(Math.PI / 8) * R;
      const s22 = Math.sin(Math.PI / 8) * R;
      const c67 = Math.cos(3 * Math.PI / 8) * R;
      const s67 = Math.sin(3 * Math.PI / 8) * R;
      const gap = 12 * S.fracT;
      const pieces = [
        [[c22, s22], [c67, s67], [-c67, s67], [-c22, s22]],
        [[c22, -s22], [c22, s22], [-c22, s22], [-c22, -s22]],
        [[c22, -s22], [-c22, -s22], [-c67, -s67], [c67, -s67]]
      ];
      const cols = ['#9FDCFF', '#6CC8FF', '#4AA8E0'];
      pieces.forEach((pc, i) => p.poly(pc.map((q) => [cx + q[0], cy - q[1] - (1 - i) * gap]), cols[i] + '55', cols[i]));
      if (S.fracT > 0.5) p.text('사다리꼴 3조각', 196, 58, { size: 11, w: 700, color: C.des });
      else {
        p.fade(ent(L, S.centK > 0 ? 0 : 3.6, 0.4));
        p.poly(octPts(cx, cy, R), null, C.white);
        p.text('합친 모양', 196, 58, { size: 11, w: 700, color: C.white });
      }
      p.fade(S.centK > 0 ? S.centK : 0);
      p.dot(cx, cy, 4, C.white);
      p.line([[cx + 6, cy], [192, 96]], C.white, 0.8);
      p.text('넓이의 무게중심', 196, 100, { size: 11, w: 700, color: C.white });
      p.text('= 설계 위치', 196, 116, { size: 10.5, color: C.mute });
      p.fade(1);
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
        p.text(sub, x + 58, 145, { align: 'center', size: 9.5, color: C.mute });
      };
      panel(18, false, '정상 톤', '도형 = 구멍');
      p.fade(ent(L, 0.6, 0.5));
      panel(166, true, '반전 톤', '도형 = 구멍의 둘레');
      p.fade(ent(L, 1.6, 0.5));
      p.text('SEM 컨택과 50% 이상 맞는 쪽을 고릅니다', 150, 164, { align: 'center', size: 10.5, w: 700, color: C.A });
      p.fade(1);
    },

    // match: every SEM − design difference votes for a shift; the true shift collects most votes
    shiftVote(p, L) {
      const x0 = 70;
      const y0 = 14;
      const s = 130;
      plotFrame(p,x0, y0, s, s, 'dx', 'dy');
      const P = 40;
      const tx = 0.35 * P;
      const ty = -0.2 * P;
      const cx = x0 + s / 2;
      const cy = y0 + s / 2;
      p.line([[cx, y0], [cx, y0 + s]], C.grid, 1);
      p.line([[x0, cy], [x0 + s, cy]], C.grid, 1);
      const k = ent(L, 0.4, 1.0);
      for (let j = -1; j <= 1; j++) {
        for (let i = -1; i <= 1; i++) {
          const x = cx + tx + i * P;
          const y = cy - ty - j * P;
          if (x < x0 + 4 || x > x0 + s - 4 || y < y0 + 4 || y > y0 + s - 4) continue;
          const n = i === 0 && j === 0 ? 1 : 0.42 - 0.12 * (Math.abs(i) + Math.abs(j));
          p.dot(x, y, 2 + 9 * n * k, i === 0 && j === 0 ? C.A : C.mute, 0.85);
        }
      }
      p.fade(ent(L, 1.6, 0.5));
      p.arrow(cx, cy, cx + tx - 3, cy - ty + 2, C.A, 1.6, 5);
      p.text('표가 가장 많은 이동', x0 + s + 8, cy - ty - 6, { size: 10.5, w: 700, color: C.A });
      p.text('= 이 사진의 이동', x0 + s + 8, cy - ty + 9, { size: 10, color: C.text });
      p.text('한 간격 옆의 후보', x0 + s + 8, y0 + 18, { size: 9.5, color: C.mute });
      p.fade(1);
      p.text('점의 크기 = 표의 수', 8, 160, { size: 9.5, color: C.mute });
    },

    // drift: a stripe's row means, its smooth curve, the common line, and the bend between them
    bendMinusLine(p, L) {
      const S = L.S;
      const f = FENCE[2];
      const x0 = 24;
      const y0 = 14;
      const w = 262;
      const h = 120;
      plotFrame(p,x0, y0, w, h, null, 'dx 행 평균 (y를 따라)');
      const ys = f.rows.map((r) => r[0]);
      const X = (Y) => x0 + 6 + (Y - ys[0]) / (ys[ys.length - 1] - ys[0]) * (w - 12);
      const Yv = (v) => y0 + h / 2 - v * 34;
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
      p.text('줄 3의 곡선', x0 + 8, y0 + h + 14, { size: 10, w: 700, color: C.f2 });
      p.text('- - 모든 줄의 직선', x0 + 92, y0 + h + 14, { size: 10, w: 600 });
      p.text(sub > 0.5 ? '휨을 뺀 뒤' : '색칠한 부분 = 빼는 휨', x0 + w, y0 + h + 14, { align: 'right', size: 10, w: 700, color: C.A });
    },

    // ransac: three pairs give the six numbers of an affine
    triangle(p, L) {
      const pts = [[50, 120], [128, 40], [190, 128]];
      const moved = [[58, 116], [134, 34], [200, 126]];
      p.poly(pts, 'rgba(255,211,110,0.1)', C.A);
      pts.forEach((q, i) => {
        p.dot(q[0], q[1], 4, C.des);
        p.fade(ent(L, 0.3 + i * 0.25, 0.4));
        p.arrow(q[0], q[1], moved[i][0], moved[i][1], C.err, 1.4, 5);
        p.dot(moved[i][0], moved[i][1], 3.4, C.sem);
        p.fade(1);
      });
      p.fade(ent(L, 1.2, 0.5));
      p.text('x′ = a·x + b·y + c', 214, 54, { size: 11, w: 700, color: C.white });
      p.text('y′ = d·x + e·y + f', 214, 72, { size: 11, w: 700, color: C.white });
      p.fade(ent(L, 1.8, 0.5));
      p.text('쌍 3개 → 식 6개', 214, 100, { size: 11, w: 700, color: C.A });
      p.text('= 숫자 6개', 214, 116, { size: 11, w: 700, color: C.A });
      p.fade(1);
      p.dot(20, 158, 3.4, C.des);
      p.text('설계', 28, 162, { size: 10, color: C.des });
      p.dot(70, 158, 3.4, C.sem);
      p.text('SEM', 78, 162, { size: 10, color: C.sem });
    },

    // report: the four kinds of term in G
    decompose(p, L) {
      const items = [['이동', 'nm', (x, y) => [x + 6, y - 4]], ['배율', 'ppm', (x, y) => [x * 1.16, y * 1.16]],
        ['회전', '°', (x, y) => [x * Math.cos(0.18) - y * Math.sin(0.18), x * Math.sin(0.18) + y * Math.cos(0.18)]], ['직교성', '°', (x, y) => [x + 0.28 * y, y]]];
      items.forEach((it, i) => {
        const cx = 40 + i * 74;
        const cy = 70;
        const sq = [[-20, -20], [20, -20], [20, 20], [-20, 20]];
        p.poly(sq.map((q) => [cx + q[0], cy + q[1]]), null, C.faint);
        p.fade(ent(L, 0.3 + i * 0.3, 0.5));
        p.poly(sq.map((q) => { const r = it[2](q[0], q[1]); return [cx + r[0], cy + r[1]]; }), 'rgba(255,180,110,0.15)', C.err);
        p.text(it[0], cx, 120, { align: 'center', size: 11.5, w: 700 });
        p.text(it[1], cx, 135, { align: 'center', size: 10, color: C.mute });
        p.fade(1);
      });
      p.text('G의 성분 (그림은 크게 과장)', 150, 18, { align: 'center', size: 10, color: C.mute });
      p.fade(ent(L, 1.8, 0.5));
      p.text('따로 적는 측정 쪽의 오차', 150, 160, { align: 'center', size: 10.5, w: 700, color: C.err });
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
      plotFrame(p,x0, y0, w, h, '사진을 가로지르는 위치 →', '밝기');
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
      p.text('문턱값 하나', x0 + w - 4, ty - 5, { align: 'right', size: 10, w: 700, color: C.A });
      p.text(k < 0.5 ? '배경이 오른쪽으로 밝아짐: 구멍 일부만 아래로' : '배경을 뺀 뒤: 모든 구멍이 문턱값 아래로', 150, 150, { align: 'center', size: 10.5, w: 700, color: k < 0.5 ? C.bad : C.sem });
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
      cell(10, 86, '비국소 평균', (i) => 0.15 + 0.7 / (1 + Math.exp(-(i - 31.5) / 1.2)) + 0.03 * NZ[i], C.f1);
      p.fade(ent(L, 1.4, 0.4));
      cell(154, 86, 'TV: 경계는 날카롭게', step, C.sem);
      p.fade(1);
    },

    // denoise: upscaling refines the pixel outline; coordinates go back by (x + 0.5) / f − 0.5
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
      stair(78, 76, 44, 6, '#5D57A6');
      p.text('원래 픽셀', 78, 144, { align: 'center', size: 10.5, w: 700 });
      p.fade(ent(L, 0.8, 0.5));
      p.arrow(132, 76, 160, 76, C.faint, 1.2, 5);
      stair(214, 76, 44, 24, '#5D57A6');
      p.text('4배로 키운 뒤', 214, 144, { align: 'center', size: 10.5, w: 700 });
      p.fade(ent(L, 1.6, 0.5));
      p.text('찾은 좌표 → 원래 픽셀: (x + 0.5) / f − 0.5', 150, 164, { align: 'center', size: 10, w: 600, color: C.A });
      p.fade(1);
    },

    // edge: the tangent from 3 points either side, and the normal searched ±5 px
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
      p.text('접선 (양옆 3점)', pts[13][0] + 6, pts[13][1] + 4, { size: 10, w: 600, color: C.f1 });
      p.fade(ent(L, 1.0, 0.5));
      p.line([[c[0], c[1] + 30], [c[0], c[1] - 30]], C.white, 1.6);
      p.arrow(c[0], c[1], c[0], c[1] - 32, C.white, 1.6, 6);
      for (let k = -5; k <= 5; k++) p.dot(c[0], c[1] - k * 6, 1.6, C.hot);
      p.text('바깥 수직선을 따라 ±5픽셀', c[0] + 10, c[1] - 26, { size: 10, w: 700 });
      p.text('1픽셀 흐린 사진에서 밝기를 읽음', c[0] + 10, c[1] - 11, { size: 9.5, color: C.mute });
      p.fade(1);
      p.text('윤곽선', cx - R * 0.72, cy - R * 0.62, { size: 10, color: C.mute });
    },

    // edge: the default mid-level rule (stage 0) and the rules for images without a bright band (stage 1)
    edgeRules(p, L) {
      const x0 = 24;
      const y0 = 20;
      const w = 254;
      const h = 108;
      plotFrame(p,x0, y0, w, h, '바깥쪽 →', '밝기');
      const X = (u) => x0 + (u + 5) / 10 * w;
      const Y = (v) => y0 + h - (v - 20) / 220 * h;
      if (L.beat === 0) {
        p.line(Array.from({ length: 41 }, (_, i) => [X(-5 + i / 4), Y(profileAt(-5 + i / 4))]), C.white, 1.6);
        p.line([[x0, Y(46)], [x0 + w, Y(46)]], C.hot, 1, [4, 3]);
        p.line([[x0, Y(212)], [x0 + w, Y(212)]], C.hot, 1, [4, 3]);
        p.fade(ent(L, 0.5, 0.5));
        p.line([[x0, Y(129)], [x0 + w, Y(129)]], C.A, 1.3);
        let u = -3;
        while (u < 0 && profileAt(u) < 129) u += 0.01;
        p.dot(X(u), Y(129), 4, C.sem);
        p.text('중간 밝기 (기본)', X(u) + 8, Y(129) + 14, { size: 10.5, w: 700, color: C.sem });
        p.fade(1);
        p.text('선형 보간으로 서브픽셀 위치', 150, 158, { align: 'center', size: 10, color: C.mute });
        return;
      }
      // a monotonic step without a rim, with noise: the steepest point wanders, the global threshold does not
      const step = (u) => 50 + 140 / (1 + Math.exp(-u / 0.9));
      p.line(Array.from({ length: 41 }, (_, i) => [X(-5 + i / 4), Y(step(-5 + i / 4) + 9 * NZ[i + 3])]), C.white, 1.6);
      p.fade(ent(L, 0.4, 0.5));
      p.line([[x0, Y(110)], [x0 + w, Y(110)]], C.A, 1.3);
      p.dot(X(-0.25), Y(110), 4, C.sem);
      p.text('문턱값: 사진 전체의 오츠 값 하나', X(-0.25) + 8, Y(110) + 15, { size: 10, w: 700, color: C.sem });
      p.fade(ent(L, 1.2, 0.5));
      [-1.3, 0.4, 1.1].forEach((u) => p.ring(X(u), Y(step(u)), 5, C.bad, 1.2));
      p.text('가장 큰 기울기: 잡음마다 다른 곳', X(1.1) + 8, Y(step(1.1)) - 8, { size: 10, w: 600, color: C.bad });
      p.fade(1);
      p.text('밝은 띠가 없는 사진 (웨이퍼 ADI 등)', 150, 158, { align: 'center', size: 10, color: C.mute });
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
      p.ctx.restore();
      // an open contour where the frame cuts a region
      p.ctx.save();
      p.ctx.beginPath();
      p.ctx.rect(40, 16, 150, 130);
      p.ctx.clip();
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
      p.text('(사진 테두리에서 끊김)', 200, 51, { size: 9.5, color: C.mute });
      p.text('화살표: 영역 바깥 방향', 40, 162, { size: 9.5, color: C.mute });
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
      p.text('방향 8개 (45°씩)', cx, 130, { align: 'center', size: 10, w: 600 });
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
      p.text('같은 방향끼리만 거리', 190, 146, { align: 'center', size: 10.5, w: 700, color: C.white });
      p.fade(1);
      p.text('— 사진 1   - - 사진 2', 190, 22, { align: 'center', size: 9.5, color: C.mute });
    },

    // slip: below half a pitch the nearest point is the same hole, above it the neighbour
    periodTrap(p, L) {
      const P = 52;
      const row = (y, off, label, ok) => {
        for (let i = 0; i < 5; i++) p.dot(30 + i * P, y, 5, C.amber);
        for (let i = 0; i < 5; i++) {
          const x = 30 + i * P + off;
          if (x > 290) continue;
          p.dot(x, y + 22, 5, C.pink);
          const near = Math.abs(off) < P / 2 ? 30 + i * P : 30 + (i + 1) * P;
          if (near < 290) p.line([[x, y + 17], [near, y + 5]], ok ? C.sem : C.bad, 1.3);
        }
        p.text(label, 8, y - 12, { size: 10.5, w: 700, color: ok ? C.sem : C.bad });
      };
      row(32, 0.3 * P, '어긋남 < 간격의 절반: 같은 컨택과 짝', true);
      p.fade(ent(L, 0.8, 0.5));
      row(108, 0.62 * P, '어긋남 > 간격의 절반: 이웃 컨택과 짝', false);
      p.fade(1);
      p.dot(212, 162, 4, C.amber);
      p.text('사진 6', 220, 166, { size: 9.5, color: C.amber });
      p.dot(256, 162, 4, C.pink);
      p.text('사진 11', 264, 166, { size: 9.5, color: C.pink });
    },

    // slip: an image's candidate shifts, judged by how many of the expected holes pair (illustrative shares)
    candidates(p, L) {
      const rows = [['한 간격 왼쪽', 0.81], ['이동 0 (스테이지 위치)', 1.0], ['한 간격 오른쪽', 0.78]];
      p.text('후보 이동마다, 이웃 모두와 짝지어진 컨택의 비율', 150, 18, { align: 'center', size: 10, w: 600 });
      rows.forEach((r, i) => {
        const y = 34 + i * 34;
        const k = ent(L, 0.3 + i * 0.3, 0.6);
        p.text(r[0], 14, y + 15, { size: 10.5, w: 600, color: i === 1 ? C.A : C.text });
        p.rect(150, y + 4, 120, 14, '#10131A', C.grid, 3);
        p.rect(150, y + 4, 120 * r[1] * k, 14, i === 1 ? C.sem : C.faint, null, 3);
        p.text(Math.round(r[1] * 100 * k) + '%', 276, y + 15, { size: 10, w: 700, color: C.text });
      });
      p.fade(ent(L, 1.6, 0.5));
      p.text('가장 잘 맞는 이동을 고릅니다. 모두 같으면', 150, 146, { align: 'center', size: 10, w: 600, color: C.A });
      p.text('가장 작은 이동(스테이지 위치에 가장 가까운 것)', 150, 161, { align: 'center', size: 10, w: 600, color: C.A });
      p.fade(1);
    },

    // models: what each image model solves for
    tileModels(p, L) {
      const items = [['평행 이동', '미지수 2', (x, y) => [x + 6, y - 5]], ['이동 + 회전', '미지수 3', (x, y) => [x * Math.cos(0.15) - y * Math.sin(0.15) + 4, x * Math.sin(0.15) + y * Math.cos(0.15)]],
        ['아핀', '미지수 6', (x, y) => [x * 1.12 + 0.2 * y, y * 0.92]]];
      items.forEach((it, i) => {
        const cx = 54 + i * 96;
        const cy = 66;
        const sq = [[-26, -26], [26, -26], [26, 26], [-26, 26]];
        p.poly(sq.map((q) => [cx + q[0], cy + q[1]]), null, C.faint);
        p.fade(ent(L, 0.3 + i * 0.35, 0.5));
        p.poly(sq.map((q) => { const r = it[2](q[0], q[1]); return [cx + r[0], cy + r[1]]; }), i % 2 ? 'rgba(255,155,203,0.15)' : 'rgba(242,194,101,0.15)', i % 2 ? C.pink : C.amber);
        p.text(it[0], cx, 122, { align: 'center', size: 11, w: 700 });
        p.text(it[1] + ' (사진마다)', cx, 138, { align: 'center', size: 9.5, color: C.mute });
        p.fade(1);
      });
      p.text('기본', 54, 156, { align: 'center', size: 10, w: 700, color: C.sem });
    },

    // models: a small scale shared by every image adds up along a long column (illustrative)
    bending(p, L) {
      const n = 12;
      const x0 = 26;
      const k = ent(L, 0.4, 1.2);
      for (let i = 0; i < n; i++) {
        const y = 150 - i * 11.5;
        const off = k * 0.9 * i * i * 0.18;
        p.rect(x0 + off, y - 10, 22, 10, i % 2 ? 'rgba(255,155,203,0.2)' : 'rgba(242,194,101,0.2)', i % 2 ? C.pink : C.amber, 1);
      }
      p.line([[x0 + 11, 150], [x0 + 11, 14]], C.faint, 1, [3, 3]);
      p.text('줄 하나 (실제는 약 250장)', x0, 168, { size: 9.5, color: C.mute });
      p.fade(ent(L, 1.4, 0.5));
      p.text('사진마다의 아핀이', 120, 50, { size: 10.5, w: 600 });
      p.text('공통의 작은 왜곡을 이어 받아', 120, 66, { size: 10.5, w: 600 });
      p.text('줄을 따라 쌓입니다', 120, 82, { size: 10.5, w: 700, color: C.bad });
      p.text('실제 데이터: 몇 %의 배율 경사,', 120, 110, { size: 10, color: C.text });
      p.text('µm 크기의 포물선 모양 이동', 120, 125, { size: 10, color: C.text });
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
      grid(52, 70, (u, v) => { const q = 1 - 0.12 * (u * u + v * v); return [u * q, v * q]; }, '통 모양', 1);
      grid(150, 70, (u, v) => { const q = 1 + 0.12 * (u * u + v * v); return [u * q, v * q]; }, '실패 모양', ent(L, 0.4, 0.5));
      grid(248, 70, (u, v) => { const a = 0.22 * (u * u + v * v); return [u * Math.cos(a) - v * Math.sin(a), u * Math.sin(a) + v * Math.cos(a)]; }, '소용돌이', ent(L, 0.8, 0.5));
      p.fade(1);
      p.text('모든 사진에 똑같이 생깁니다 (크게 과장)', 150, 160, { align: 'center', size: 10, color: C.mute });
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
      p.text('사진마다의 이동·아핀이 맡음', 196, 35, { size: 9.5, color: C.mute });
      p.fade(ent(L, 0.4, 0.5));
      p.text('2차', 16, 72, { size: 10, w: 700, color: C.A });
      t2.forEach((s, i) => box(p, 64 + i * 42, 58, 36, 22, s, { edge: C.A, color: C.white }));
      p.fade(ent(L, 0.9, 0.5));
      p.text('3차', 16, 110, { size: 10, w: 700, color: C.A });
      t3.forEach((s, i) => box(p, 64 + i * 42, 96, 36, 22, s, { edge: C.A, color: C.white }));
      p.fade(ent(L, 1.5, 0.5));
      p.text('방향마다 7개 × 2 (x, y) = 숫자 14개', 150, 150, { align: 'center', size: 11, w: 700, color: C.A });
      p.text('u, v: 사진 중심에서 잰 위치', 150, 166, { align: 'center', size: 9.5, color: C.mute });
      p.fade(1);
    },

    // iters: samples needed for 99.9 % against the inlier ratio, and where this example stopped
    iterCurve(p, L) {
      const x0 = 40;
      const y0 = 14;
      const w = 240;
      const h = 116;
      plotFrame(p,x0, y0, w, h, '인라이어 비율 w', '필요한 반복 N');
      const N = (w2) => Math.log(1 - 0.999) / Math.log(1 - w2 * w2 * w2);
      const X = (w2) => x0 + (w2 - 0.05) / 0.93 * w;
      const Y = (n) => y0 + h - Math.log10(Math.max(1, n)) / 4 * h;
      [1, 10, 100, 1000, 10000].forEach((n, i) => {
        p.line([[x0, Y(n)], [x0 + w, Y(n)]], C.grid, 1);
        p.text(String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ','), x0 - 4, Y(n) + 3, { align: 'right', size: 9, color: C.mute });
        if (i === 4) p.text('상한', x0 + w - 4, Y(n) - 3, { align: 'right', size: 9, color: C.mute });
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
        p.text(String(q[1]).replace(/\B(?=(\d{3})+(?!\d))/g, ','), X(q[0]) + 5, Y(q[1]) - 5, { size: 10, w: 700 });
      });
      const last = ITERS[ITERS.length - 1];
      const wr = last.best / CON.length;
      p.fade(ent(L, 1.4, 0.5));
      p.dot(X(wr), Y(last.need), 4, C.A);
      p.text('이 예: w ' + wr.toFixed(2) + ' → ' + last.need + '번', X(wr) - 6, Y(last.need) + 16, { align: 'right', size: 10, w: 700, color: C.A });
      p.fade(1);
    },

    // iters: a good sample and one the area test rejects
    degenerate(p, L) {
      p.poly([[30, 120], [90, 40], [140, 124]], 'rgba(127,224,176,0.12)', C.sem);
      [[30, 120], [90, 40], [140, 124]].forEach((q) => p.dot(q[0], q[1], 4, C.sem));
      checkMark(p, 84, 148, 7, C.sem);
      p.text('쓸 수 있음', 98, 152, { size: 10.5, w: 700, color: C.sem });
      p.fade(ent(L, 0.5, 0.5));
      const bad = [[170, 96], [222, 88], [282, 80]];
      p.poly(bad, 'rgba(255,107,107,0.12)', C.bad);
      bad.forEach((q) => p.dot(q[0], q[1], 4, C.bad));
      crossMark(p, 196, 146, 6, C.bad);
      p.text('거의 한 줄', 210, 150, { size: 10.5, w: 700, color: C.bad });
      p.fade(ent(L, 1.2, 0.5));
      p.text('삼각형 넓이 < 평균 제곱 거리 × 0.001 → 버림', 150, 22, { align: 'center', size: 10, w: 600, color: C.text });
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
      p.text('창 높이', 194, 40, { size: 10.5, w: 700, color: C.f1 });
      p.text('창마다 모든 컨택으로', 194, 70, { size: 10, w: 600 });
      p.text('최소제곱 아핀', 194, 85, { size: 10, w: 600 });
      p.text('컨택마다', 194, 112, { size: 10, w: 600, color: C.A });
      p.text('가장 가까운 창 하나', 194, 127, { size: 10, w: 600, color: C.A });
      p.text('설계 y ↑', 8, 24, { size: 10, color: C.mute });
    },

    // views: three ways to measure a profile's range (illustrative profile)
    ramp(p, L) {
      const x0 = 24;
      const y0 = 20;
      const w = 250;
      const h = 106;
      plotFrame(p,x0, y0, w, h, 'y →', '행 평균');
      const v = (u) => 0.5 * Math.sin(u * 2.4) + 0.9 * u + 0.08 * Math.sin(u * 23);
      const X = (u) => x0 + 6 + u / 2.2 * (w - 12);
      const Y = (q) => y0 + h - 14 - (q + 0.4) * 34;
      const pts = [];
      for (let i = 0; i <= 88; i++) pts.push([X(i / 40), Y(v(i / 40))]);
      p.line(pts, C.A, 1.6);
      p.fade(ent(L, 0.4, 0.5));
      p.line([[x0 + w - 14, Y(-0.25)], [x0 + w - 14, Y(1.97)]], C.white, 1.2);
      p.text('전체 범위', x0 + w - 18, Y(1.97) - 2, { align: 'right', size: 10, w: 700 });
      p.fade(ent(L, 1.0, 0.5));
      p.line([[X(0.7), Y(v(0.7))], [X(0.7), Y(v(1.9))]], C.sem, 1.2, [3, 3]);
      p.line([[X(0.7), Y(v(1.9))], [X(1.9), Y(v(1.9))]], C.sem, 1.2, [3, 3]);
      p.text('가장 큰 경사 구간', X(0.72) + 4, Y(v(1.2)) + 18, { size: 10, w: 700, color: C.sem });
      p.fade(1);
      p.text('잡음의 8배보다 크게 꺾이는 곳에서 나눕니다', 150, 160, { align: 'center', size: 10, color: C.mute });
    },

    // views: the amplitude spectrum of a row profile (Lomb–Scargle; illustrative)
    spectrum(p, L) {
      const x0 = 30;
      const y0 = 18;
      const w = 250;
      const h = 110;
      plotFrame(p,x0, y0, w, h, '주파수 →', '진폭');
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
      p.text('봉우리: 짧은 주기의 신호', px - 8, y0 + 14, { align: 'right', size: 10.5, w: 700, color: C.A });
      p.fade(1);
      p.text('1 / 길이', x0, y0 + h + 13, { size: 9, color: C.mute });
      p.text('1 / (2 × 행 간격)', x0 + w, y0 + h + 26, { align: 'right', size: 9, color: C.mute });
    }
  };
