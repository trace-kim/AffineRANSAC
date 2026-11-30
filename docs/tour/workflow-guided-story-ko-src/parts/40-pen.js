  const $ = (id) => document.getElementById(id);
  const mk = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const setText = (n, v) => { if (n.textContent !== v) n.textContent = v; };

  // ---------- close-up drawings shown in the note ----------
  // Logical canvas 300 x 170, redrawn every frame from lm.live(): the same S (the sample RANSAC is at,
  // how far a bend is subtracted, …) the 3D view drew, so both show the same instant.
  const LW = 300;
  const LH = 170;
  // Colours by meaning, the same as in the 3D view: design sky blue, SEM centres mint, errors orange, an
  // outlier red, contact A gold, the two kinds of image amber and pink, the drift fences violet, sky and
  // amber; hot the lavender of a highlight.
  const C = {
    des: '#6CC8FF', sem: '#7FE0B0', err: '#FFB46E', bad: '#FF6B6B', A: '#FFD36E', amber: '#F2C265', pink: '#FF9BCB',
    f0: '#A99BFF', f1: '#8FD3FF', f2: '#F2A65A', hot: '#D6D0FF',
    text: '#D5DAE3', mute: '#98A2B3', faint: '#6B7586', grid: '#20252F', line: '#3A4252', body: '#1A1F29', cell: '#2B313D',
    white: '#F2F4F8'
  };
  const frac = (x) => x - Math.floor(x);
  const clamp01 = (x) => Math.max(0, Math.min(1, x));
  const smooth = (t) => t * t * (3 - 2 * t);
  const mixPt = (a, b, f) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
  const pen = (ctx) => {
    // fade(a) dims everything drawn after it (a group of shapes); each call's own alpha multiplies it.
    let base = 1;
    const alpha = (a) => { ctx.globalAlpha = base * (a == null ? 1 : a); };
    const path = (pts) => {
      ctx.beginPath();
      pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])));
    };
    const P = {
      ctx: ctx,
      fade(a) {
        base = a == null ? 1 : Math.max(0, Math.min(1, a));
        ctx.globalAlpha = base;
      },
      text(s, x, y, o) {
        o = o || {};
        // nothing smaller than 10.5: the note shows the canvas at about its logical size
        o.size = Math.max(10.5, o.size || 10.5);
        ctx.font = (o.w || 500) + ' ' + o.size + 'px ' + FONT;
        ctx.textAlign = o.align || 'left';
        ctx.textBaseline = 'alphabetic';
        if (o.bg) {
          const w = ctx.measureText(s).width;
          const x0 = o.align === 'center' ? x - w / 2 : (o.align === 'right' ? x - w : x);
          ctx.fillStyle = 'rgba(12,14,19,0.82)';
          ctx.fillRect(x0 - 3, y - (o.size || 10) - 1, w + 6, (o.size || 10) + 5);
        }
        ctx.fillStyle = o.color || C.text;
        alpha(o.alpha);
        ctx.fillText(s, x, y);
        alpha(1);
      },
      line(pts, color, w, dash, a) {
        path(pts);
        ctx.strokeStyle = color;
        ctx.lineWidth = w || 1;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.setLineDash(dash || []);
        alpha(a);
        ctx.stroke();
        ctx.setLineDash([]);
        alpha(1);
      },
      poly(pts, fill, stroke, a) {
        path(pts);
        ctx.closePath();
        alpha(a);
        if (fill) { ctx.fillStyle = fill; ctx.fill(); }
        if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
        alpha(1);
      },
      arrow(x1, y1, x2, y2, color, w, hd) {
        const a = Math.atan2(y2 - y1, x2 - x1);
        const h = hd || 5;
        P.line([[x1, y1], [x2 - Math.cos(a) * h * 0.6, y2 - Math.sin(a) * h * 0.6]], color, w);
        P.poly([[x2, y2], [x2 - h * Math.cos(a - 0.45), y2 - h * Math.sin(a - 0.45)], [x2 - h * Math.cos(a + 0.45), y2 - h * Math.sin(a + 0.45)]], color);
      },
      dot(x, y, r, color, a) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = color;
        alpha(a);
        ctx.fill();
        alpha(1);
      },
      ellipse(x, y, rx, ry, color, a) {
        ctx.beginPath();
        ctx.ellipse(x, y, Math.max(0.1, rx), Math.max(0.1, ry), 0, 0, Math.PI * 2);
        ctx.fillStyle = color;
        alpha(a);
        ctx.fill();
        alpha(1);
      },
      ring(x, y, r, color, w, a, dash) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.lineWidth = w || 1;
        ctx.setLineDash(dash || []);
        alpha(a);
        ctx.stroke();
        ctx.setLineDash([]);
        alpha(1);
      },
      rect(x, y, w, h, fill, stroke, rad) {
        ctx.beginPath();
        if (rad && ctx.roundRect) ctx.roundRect(x, y, w, h, Math.min(rad, Math.abs(w) / 2, Math.abs(h) / 2));
        else ctx.rect(x, y, w, h);
        if (fill) { ctx.fillStyle = fill; ctx.fill(); }
        if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
      },
      glow(x, y, r, rgb, a) {
        if (!(a > 0.01) || !(r > 0.5)) return;
        const gr = ctx.createRadialGradient(x, y, 0, x, y, r);
        gr.addColorStop(0, 'rgba(' + rgb + ',1)');
        gr.addColorStop(1, 'rgba(' + rgb + ',0)');
        ctx.globalCompositeOperation = 'lighter';
        alpha(Math.min(1, a));
        ctx.fillStyle = gr;
        ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
        alpha(1);
        ctx.globalCompositeOperation = 'source-over';
      },
      clipCircle(x, y, r) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.clip();
      },
      unclip() { ctx.restore(); }
    };
    return P;
  };
