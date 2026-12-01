  // The reader moves one beat (one or two sentences) at a time. The beat's sentence appears in a note
  // inside the 3D view, right beside the part of the model it describes and tied to it by a leader line;
  // the model, the camera and the names and values shown on the model change with the beat. The side card
  // holds only the chapter's brief, which stays the same through the chapter. The chapters follow the
  // parts of the model from the bottom up, so a click on a part opens the chapter of that part, and the
  // note then offers the way back to where the reader was.
  // A beat with more behind it offers a deep dive (더 깊이 보기): a short branch of beats of its own, in the
  // same 3D view, which leads back to that beat at its end (or from its first beat, with ←). Autoplay never
  // takes a branch; inside one it goes on with the beat after the one that offered it.
  const state = { sel: null, beat: 0, prog: 0, playing: false, free: false, cmd: { type: 'none', n: 0 }, fly: { n: 0 }, replay: { n: 0 }, labelsOn: true, resume: null, back: null, seen: {} };
  let lm = null;
  let sceneError = '';
  let el = null;
  let stepEls = [];
  let markerEls = [];
  let shownIdx = -1;
  const ui = {
    step: null, spot: null, mode: null, dotEls: [], labels: [], leader: null, route: null, ctx: null, pen: null, drawErr: false,
    bandH: {}, docks: {}, placed: '', pos: null, missing: {}, tip: null, back: null
  };
  const calm = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };

  // A step is a chapter of the tour or a deep dive; a deep dive belongs to the chapter whose beat offers it
  // (its home), which the strip, the markers and the tips go by.
  const indexOf = (id) => CHAPTERS.findIndex((p) => p.id === id);
  const stepOf = (id) => CHAPTERS[indexOf(id)] || DEEP.find((d) => d.id === id) || null;
  const homeOf = (s) => (s && s.parent ? CHAPTERS[indexOf(s.parent)] : s);
  const curStep = () => stepOf(state.sel);
  const chapterOf = (place) => CHAPTERS.find((c) => c.place === place) || null;
  const setState = (patch) => { Object.assign(state, patch); render(); };
  // Opens a step at a beat. back: the way back to offer (a click on the model passes where the reader
  // was); otherwise the way back stays only while the reader stays in the chapter that click opened (its
  // deep dives included).
  const go = (id, beat, back) => {
    const ch = stepOf(id);
    if (!ch) return;
    const b = beat === 'last' ? ch.beats.length - 1 : Math.max(0, Math.min(ch.beats.length - 1, beat || 0));
    const home = homeOf(ch);
    const keep = back !== undefined ? back : (home === homeOf(curStep()) ? state.back : null);
    if (ch.parent) state.seen[ch.id] = true;
    setState({ sel: id, beat: b, prog: 0, back: keep && homeOf(stepOf(keep.sel)) !== home ? keep : null });
  };
  const atEnd = () => {
    const ch = curStep();
    return !!ch && !ch.parent && ch.n === CHAPTERS.length && state.beat === ch.beats.length - 1 && state.prog >= 1;
  };

  const H = {
    begin(playing) { setState({ sel: CHAPTERS[0].id, beat: 0, prog: 0, playing: !!playing, free: false, back: null }); },
    play() {
      if (!state.sel || (!state.playing && atEnd())) { H.begin(true); return; }
      setState({ playing: !state.playing, free: false });
    },
    free() { setState({ free: !state.free, playing: false }); },
    restart() { setState({ sel: null, prog: 0, playing: false, free: false, back: null, cmd: { type: 'home', n: state.cmd.n + 1 } }); },
    next() {
      // in 자유 탐색 the explanation is hidden: the first press brings it back where it was
      if (state.free && state.sel) { setState({ free: false }); return; }
      const ch = curStep();
      if (!ch) { H.begin(false); return; }
      if (state.beat < ch.beats.length - 1) setState({ beat: state.beat + 1, prog: 0 });
      else if (ch.parent) H.ret();
      else if (ch.n < CHAPTERS.length) go(CHAPTERS[ch.n].id, 0);
      else H.restart();
    },
    prev() {
      if (state.free && state.sel) { setState({ free: false }); return; }
      const ch = curStep();
      if (!ch) return;
      if (state.beat > 0) setState({ beat: state.beat - 1, prog: 0 });
      else if (ch.parent) H.ret();
      else if (ch.n > 1) go(CHAPTERS[ch.n - 2].id, 'last');
    },
    beat(k) { if (curStep()) go(state.sel, k); },
    // into the deep dive the beat offers, and out of it to that beat
    deep() {
      const ch = curStep();
      const b = ch && !ch.parent ? ch.beats[state.beat] : null;
      if (b && b.deep) go(b.deep, 0);
    },
    ret() {
      const ch = curStep();
      if (ch && ch.parent) go(ch.parent, ch.from);
    },
    // the button above the note: out of a deep dive, or back to the chapter and beat the reader left by
    // clicking a part of the model
    back() {
      const ch = curStep();
      state.playing = false;
      if (ch && ch.parent) { H.ret(); return; }
      const b = state.back;
      if (!b) return;
      go(b.sel, b.beat, null);
    },
    // Replays the beat's own motion (tiles dropping, rows flying, links appearing) from its start.
    replay() { if (curStep()) setState({ prog: 0, replay: { n: state.replay.n + 1 } }); },
    // Camera tools. Manual zoom holds the view; 시점 초기화 returns to the guided view of the current beat.
    zoom(d) { setState({ cmd: { type: d > 0 ? 'zoomIn' : 'zoomOut', n: state.cmd.n + 1 } }); },
    home() {
      // the beat's guided view; in 자유 탐색 the whole model, where every marker shows (after a marker has
      // flown the camera to its part, this is the way back to the others)
      if (state.sel && !state.free) setState({ fly: { n: state.fly.n + 1 } });
      else setState({ cmd: { type: 'home', n: state.cmd.n + 1 } });
    },
    toggleLabels() { setState({ labelsOn: !state.labelsOn }); }
  };

  // A part clicked in the 3D view or on a marker opens its chapter at the first beat, and the chapter the
  // reader came from is kept as the way back (the first one, while the reader keeps clicking around).
  // Clicking the part the current chapter is about flies the camera back to the beat's view; clicking the
  // part of the chapter kept as the way back returns to the beat the reader left.
  function scenePick(place) {
    if (!place) return;
    const ch = chapterOf(place);
    if (!ch) return;
    const cur = curStep();
    if (cur && homeOf(cur) === ch) { setState({ fly: { n: state.fly.n + 1 } }); return; }
    state.playing = false;
    if (state.back && homeOf(stepOf(state.back.sel)) === ch) { go(state.back.sel, state.back.beat, null); return; }
    go(ch.id, 0, state.back || (cur ? { sel: cur.id, beat: state.beat } : null));
  }

  // Autoplay: each beat stays for its own sec, then the next beat (or chapter) follows. At the end of a
  // deep dive the tour goes on from the beat after the one that offered it.
  function tick() {
    if (!state.playing || state.free) return;
    const ch = curStep();
    if (!ch) return;
    const b = ch.beats[state.beat];
    const prog = state.prog + 0.2 / (b ? b.sec : 8);
    if (prog < 1) { setState({ prog: prog }); return; }
    if (state.beat < ch.beats.length - 1) { setState({ beat: state.beat + 1, prog: 0 }); return; }
    const home = homeOf(ch);
    const k = ch.parent ? ch.from + 1 : home.beats.length;
    if (k < home.beats.length) go(home.id, k);
    else if (home.n < CHAPTERS.length) go(CHAPTERS[home.n].id, 0);
    else setState({ playing: false, prog: 1 });
  }

  // **term** becomes <strong>, ==phrase== the beat's key phrase (<mark>); a hyphenated Latin word or a
  // number with its unit never breaks across lines.
  const NOWRAP = /([A-Za-z][A-Za-z0-9.]*(?:[-–][A-Za-z0-9.]+)+|\d[\d,.]* (?:nm|µm|ppm|%))/g;
  function rich(node, s) {
    node.textContent = '';
    String(s).split(/==(.+?)==/g).forEach((seg, j) => {
      if (!seg) return;
      const host = j % 2 ? node.appendChild(mk('mark', 'st-key')) : node;
      seg.split(/\*\*(.+?)\*\*/g).forEach((part, i) => {
        if (!part) return;
        if (i % 2) { host.appendChild(mk('strong', null, part)); return; }
        part.split(NOWRAP).forEach((x, k) => {
          if (!x) return;
          host.appendChild(k % 2 ? mk('span', 'nw', x) : document.createTextNode(x));
        });
      });
    });
    return node;
  }
  const paras = (m) => (Array.isArray(m) ? m : [m]).filter(Boolean);
  const link = (label, url) => {
    const a = mk('a', null, label);
    a.href = url;
    a.target = '_blank';
    a.rel = 'noopener';
    return a;
  };
  // the particle 로/으로 after a word (after ㄹ or a vowel 로; a Latin letter as it is read)
  const ro = (w) => {
    const c = w.charCodeAt(w.length - 1);
    if (c >= 0xAC00 && c <= 0xD7A3) {
      const f = (c - 0xAC00) % 28;
      return f === 0 || f === 8 ? '로' : '으로';
    }
    return /[lmnr]$/i.test(w) ? '으로' : '로';
  };

  // ---------- names and counts shown on the model ----------
  // DATA[name](L) gives the labels of a beat from the live state: [text, anchor, side(s), class]. No label
  // gives a value of the example in nm (18-data.js says why): names, and counts of the dots on the screen.
  // the first name is written out, the other two continue it, so that the three fit side by side
  const stripes = (keys) => [['스트라이프 1 ↑', keys[0], 'ns', 'is-cat'], ['2 ↓', keys[1], 'ns', 'is-cat'], ['3 ↑', keys[2], 'ns', 'is-cat']];
  // the plates, named by their chapters, at their east edges
  const levelNames = () => PARTS.map((r, k) => [chapterOf(r[0]).n + '. ' + r[1], 'L' + k + 'e', 'e', '']);
  const DATA = {
    levels: levelNames,
    // the steps that can be done in several ways, named at the front-left corners of their plates
    methods: () => levelNames().concat([['방법: 영역 고르기 · 경계 다듬기', 'L1w', 'w', 'is-att'], ['방법 4가지', 'L3w', 'w', 'is-att'], ['방법 2가지', 'L6w', 'w', 'is-att']]),
    // the two halves of the work, beside the plates each covers
    halves: () => [['이미지를\n하나의 좌표로', 'half1', 'w', 'is-wrap is-gold'], ['설계와 비교하고\n측정 오차 덜어 내기', 'half2', 'w', 'is-wrap is-att']],
    // contacts A and B at the bottom of the stack, and where their errors come out at its top
    lanes: () => [['컨택홀 A', 'laneA0', 'e', 'is-gold'], ['컨택홀 B', 'laneB0', 'w', 'is-bad'], ['A의 오차', 'laneA8', 'e', 'is-gold'], ['B의 오차', 'laneB8', 'w', 'is-bad']],
    // the direction each stripe is taken in (design +y is up the screen in these views), on the mask and
    // on the calibration plate
    order: () => stripes(['fpS0', 'fpS1', 'fpS2']),
    order6: () => stripes(['st6S0', 'st6S1', 'st6S2']),
    // the sample RANSAC is at and, once its model has been applied, how many of the plate's holes agree with it
    iter: (L) => {
      const k = L.S.iter;
      if (k < 0) return [];
      const counted = L.S.colorK > 0.5;
      return [['표본 ' + (k + 1) + (counted ? ' · 들어맞은 점 ' + ITERS[k].n + ' / ' + CON.length : ''), 'caNE', 'n', 'is-num']];
    },
    outl: () => [['인라이어 ' + NUM.inl + ' · 아웃라이어 ' + NUM.outl, 'caNE', 'n', 'is-num'], ['B', 'caB', 'e', 'is-bad']]
  };
  // ---------- the card: the chapter's brief ----------
  function fillStep(ch) {
    const home = homeOf(ch);
    // a deep dive is named as one, with the chapter it belongs to
    el.card.classList.toggle('is-deep', !!ch.parent);
    el.note.classList.toggle('is-deep', !!ch.parent);
    setText(el.group, ch.parent ? (ch.method ? '방법 · ' : '더 깊이 보기 · ') + home.short : ch.group);
    setText(el.num, home.n + ' / ' + CHAPTERS.length);
    setText(el.title, ch.name);
    rich(el.brief, ch.brief);
    // what goes into the step and what comes out of it (a chapter's; a deep dive has none)
    el.io.hidden = !ch.io;
    if (ch.io) {
      setText(el.ioIn, ch.io[0]);
      setText(el.ioOut, ch.io[1]);
    }
    // the ways this step can be done: what is chosen, and the choices (the default named first)
    el.methods.hidden = !(ch.methods && ch.methods.length);
    el.methodList.replaceChildren(...(ch.methods || []).map((m) => {
      const d = mk('div');
      d.append(mk('dt', null, m[0]), mk('dd', null, m[1]));
      return d;
    }));
    el.terms.hidden = !(ch.terms && ch.terms.length);
    el.terms.replaceChildren();
    if (!el.terms.hidden) {
      el.terms.appendChild(mk('p', 'st-terms-h', ch.parent ? '여기서 나온 용어' : '이 단계의 용어'));
      ch.terms.forEach((t) => {
        const d = mk('div');
        d.append(mk('dt', null, t[0]), mk('dd', null, t[1]));
        el.terms.appendChild(d);
      });
    }
    el.illus.hidden = !ch.note;
    setText(el.illus, ch.note || '');
    el.moreText.replaceChildren(...paras(ch.more).map((m) => rich(mk('p'), m)));
    if (ch.links) {
      const ul = mk('ul');
      ch.links.forEach((l) => { const li = mk('li'); li.appendChild(link(l[0], l[1])); ul.appendChild(li); });
      el.moreText.appendChild(ul);
    }
    const parts = [mk('span', null, '출처 · ')];
    ch.src.forEach((k, i) => {
      if (i) parts.push(document.createTextNode(' · '));
      parts.push(link(SOURCES[k][0], SOURCES[k][1]));
    });
    el.src.replaceChildren(...parts);
    el.more.open = false;
    ui.dotEls = ch.beats.map((b, k) => {
      const d = mk('button', 'st-dot');
      d.type = 'button';
      d.setAttribute('aria-label', '설명 ' + (k + 1) + ' / ' + ch.beats.length);
      d.addEventListener('click', () => H.beat(k));
      return d;
    });
    el.dots.replaceChildren(...ui.dotEls);
    el.card.scrollTop = 0;
  }

  // The beat as the scene and the note need it: the chapter's defaults with the beat's own values.
  function beatOf(ch, k) {
    const B = ch.beats[k];
    return {
      t: B.t, at: B.at, lead: B.lead || B.at, look: B.look || [], data: B.data || null, pic: B.pic || null, pb: B.pb || 0,
      dir: B.dir || ch.dir, ph: B.ph != null ? B.ph : ch.ph, emph: B.emph || ch.emph, view: B.view || ch.view, side: B.side || null,
      deep: B.deep || null
    };
  }
  // The side of the subject the note takes: the beat's own, or its view's.
  const baseDock = (B) => B.side || (lm ? lm.viewDock(B.view) : 'e');
  // The space between the subject and the note beside it, and under the subject when the note is below
  // it (for the names written under the model).
  const NOTE_GAP = 12;
  const S_GAP = 24;
  // The side of the subject the note takes. Each side leaves the subject a different size (a wide row of
  // tiles is larger under a note above it than beside one) and puts the note at a different distance from
  // the part the beat is about (a note beside ‘는’, the rightmost lane, is right next to it). The side with
  // the shorter leader wins unless it makes the subject much smaller; the view's own side wins near-ties.
  // The choice is kept for the beat (a part that moves, such as a row flying out of the table, does not
  // move the note to another side) until the chapter or the window size changes.
  function dockOf(B) {
    const d = baseDock(B);
    if (B.side || !lm || ui.mode !== 'float') return d;
    const key = B.view + '|' + B.at + '|' + el.root.clientWidth + 'x' + el.root.clientHeight;
    if (ui.docks[key]) return ui.docks[key];
    const sz = lm.viewSize(B.view);
    if (!sz) return d;
    const F = freeRect();
    const nw = el.note.offsetWidth;
    const nh = ui.bandH[B.view] || el.note.offsetHeight;
    // px per scene unit the subject gets in the room that side leaves (the camera keeps 8 % for perspective)
    const fit = (k) => {
      const w = F.r - F.l - (k === 'e' || k === 'w' ? nw + 2 * NOTE_GAP : 0);
      const h = F.b - F.t - (k === 'n' || k === 's' ? nh + 2 * NOTE_GAP + (k === 's' ? S_GAP : 0) : 0);
      return w < 150 || h < 150 ? 0 : Math.min(w / sz[0], h / sz[1]) / 1.08;
    };
    const uv = lm.anchorIn(B.at, B.view);
    const c01 = (x) => Math.max(0, Math.min(1, x));
    // the leader's length if the note took side k: from the subject's edge on that side to the part
    const lead = (k) => {
      if (!uv) return 0;
      const u = 0.5 + (c01(uv[0]) - 0.5) / 1.08;
      const v = 0.5 + (c01(uv[1]) - 0.5) / 1.08;
      const s = fit(k) * 1.08;
      return s * (k === 'e' ? (1 - u) * sz[0] : k === 'w' ? u * sz[0] : k === 'n' ? v * sz[1] : (1 - v) * sz[1]);
    };
    const fits = { e: fit('e'), w: fit('w'), n: fit('n') };
    const top = Math.max(fits.e, fits.w, fits.n) || 1;
    // A px of leader weighs as much as half a percent of the subject's size. Right of the model there is
    // only empty space; a note above the subject or left of it covers the rest of the model when the model
    // goes on there, and pays for that. (Below the subject lie the tiles and the sentence, which every
    // chapter leans on: the note goes there only when a beat asks for it.)
    // A side that leaves the subject under 55 % of its best size is out: on a small screen the names and
    // values on the model would no longer fit between its parts.
    const cov = lm.viewCovers(B.view);
    const cost = (k) => (fits[k] >= 0.55 * top ? lead(k) + 200 * (1 - fits[k] / top) + (cov[k] ? (k === 'n' ? 40 : 20) : 0) - (k === d ? 12 : 0) : Infinity);
    let best = d;
    ['e', 'n', 'w'].forEach((k) => { if (cost(k) < cost(best)) best = k; });
    ui.docks[key] = best;
    ui.dockWhy = ['e', 'n', 'w'].map((k) => k + ': fit ' + Math.round(fits[k]) + ' lead ' + Math.round(lead(k)) + ' cost ' + Math.round(cost(k))).join(', ');
    return best;
  }

  function fillNote(ch, k, B) {
    rich(el.say, B.t);
    el.fig.hidden = !B.pic;
    el.note.classList.toggle('has-pic', !!B.pic);
    if (B.pic) el.mech.setAttribute('aria-label', '그림: ' + ch.name);
    // the deep dive this beat offers: what it explains and how long it is (once seen, a way to see it again)
    const d = B.deep ? stepOf(B.deep) : null;
    el.deep.hidden = !d;
    if (d) {
      const seen = !!state.seen[d.id];
      el.deep.classList.toggle('is-seen', seen);
      // a dive that is one of the step's methods says so
      const tag = d.method ? '방법 자세히 보기' : '더 깊이 보기';
      setText(el.deepTag, tag);
      setText(el.deepLabel, d.label);
      setText(el.deepN, seen ? '다시 보기' : '설명 ' + d.beats.length + '개');
      el.deep.setAttribute('aria-label', tag + ': ' + d.label + ' (설명 ' + d.beats.length + '개)');
      el.deep.title = d.name;
    }
  }

  // The tallest note among the chapter's beats that share a view: the room the camera leaves above or
  // below the subject is the same for all of them, so the model does not jump between beats.
  // (The caller fills the note with the current beat afterwards.)
  function measureBands(ch) {
    ui.bandH = {};
    ui.docks = {};
    ch.beats.forEach((b, k) => {
      const B = beatOf(ch, k);
      fillNote(ch, k, B);
      ui.bandH[B.view] = Math.max(ui.bandH[B.view] || 0, el.note.offsetHeight);
    });
  }

  // ---------- layout: where the model and the note go ----------
  // float: the note in the 3D view beside its part. side (a landscape window too small for that, such as a
  // tablet held sideways): the note in the card at the left, the model beside it. sheet: the note in a
  // card under the model.
  const noteMode = () => {
    const w = el.root.clientWidth;
    const h = el.root.clientHeight;
    if (w >= 1000 && h >= 540) return 'float';
    return w >= 760 && h >= 480 && w > h * 1.15 ? 'side' : 'sheet';
  };
  // The part of the screen no panel covers (float mode).
  function freeRect() {
    const root = el.root.getBoundingClientRect();
    const cardR = !el.card.hidden ? el.card.getBoundingClientRect().right - root.left : 0;
    return {
      l: cardR + 18, r: el.tools.getBoundingClientRect().left - root.left - 14,
      t: el.top.offsetHeight + 8, b: el.nav.getBoundingClientRect().top - root.top - 12
    };
  }
  // 자유 탐색: the free-mode markers show only here, so that none shows through a panel.
  function markerClip() {
    if (ui.mode !== 'sheet') return freeRect();
    const root = el.root.getBoundingClientRect();
    const navT = el.nav.getBoundingClientRect().top - root.top;
    // in sheet mode the tools are a row under the top bar
    const t = Math.max(el.top.offsetHeight, el.tools.getBoundingClientRect().bottom - root.top);
    return { l: 0, r: root.width, t: t, b: el.card.hidden ? navT : Math.min(navT, el.card.getBoundingClientRect().top - root.top) };
  }
  // The room the camera fits the subject into, and the side of it the note takes.
  function stage(B) {
    const root = el.root.getBoundingClientRect();
    const W = root.width;
    const Hh = root.height;
    const topH = el.top.offsetHeight;
    const navT = el.nav.getBoundingClientRect().top - root.top;
    // 자유 탐색: the camera fits the whole model (or a chosen part) into the area the markers may use, less a
    // strip at the top where the topmost marker keeps its name
    if (state.free) {
      const c = markerClip();
      return { room: { l: c.l, r: c.r, t: c.t + 20, b: c.b }, dock: 'c' };
    }
    if (!B) {
      // intro: beside the intro card where it stands at the left, under it where it spans the screen
      const r = el.hero.getBoundingClientRect();
      if (ui.mode !== 'sheet') return { room: { l: r.right - root.left + 16, r: W - 16, t: topH, b: navT }, dock: null };
      return { room: { l: 0, r: W, t: Math.min(r.bottom - root.top, Hh - 260), b: Hh - 80 }, dock: null };
    }
    // side: the model centred in the space right of the card (which carries the note)
    if (ui.mode === 'side') return { room: freeRect(), dock: 'c' };
    if (ui.mode === 'sheet') {
      const toolsB = el.tools.getBoundingClientRect().bottom - root.top;
      return { room: { l: 10, r: W - 10, t: Math.max(topH, toolsB) + 4, b: el.card.getBoundingClientRect().top - root.top - 8 }, dock: 'c' };
    }
    const F = freeRect();
    const dock = dockOf(B);
    const nw = el.note.offsetWidth;
    const band = (ui.bandH[B.view] || el.note.offsetHeight) + 2 * NOTE_GAP;
    const room = { l: F.l, r: F.r, t: F.t, b: F.b };
    if (dock === 'e') room.r = F.r - nw - 2 * NOTE_GAP;
    else if (dock === 'w') room.l = F.l + nw + 2 * NOTE_GAP;
    else if (dock === 's') room.b = F.b - band - S_GAP;
    else room.t = F.t + band;
    return { room: room, dock: dock };
  }

  // Float mode: the note goes right against the subject (the box the camera fitted it into), level with
  // the part it describes. Within a chapter it keeps its place unless that part has moved far, so the
  // controls stay under the pointer.
  function placeNote(B, step) {
    const F = freeRect();
    const w = el.note.offsetWidth;
    const h = el.note.offsetHeight;
    const dock = dockOf(B);
    const a = lm.screenOf(B.at, true);
    const S = lm.spotBox();
    const clampTo = (v, lo, hi) => Math.max(lo, Math.min(Math.max(lo, hi), v));
    let x;
    let y;
    if (dock === 'e' || dock === 'w') {
      if (dock === 'e') x = S ? clampTo(S.r + NOTE_GAP, F.l, F.r - w) : F.r - w;
      else x = S ? clampTo(S.l - NOTE_GAP - w, F.l, F.r - w) : F.l;
      y = clampTo((a ? a.y : (F.t + F.b) / 2) - h * 0.42, F.t, F.b - h);
    } else {
      x = clampTo((a ? a.x : (F.l + F.r) / 2) - w / 2, F.l, F.r - w);
      // the bottom edge (and the controls on it) does not move between the chapter's beats
      if (dock === 's') y = S ? clampTo(S.b + S_GAP, F.t, F.b - h) : F.b - h;
      else y = S ? clampTo(S.t - NOTE_GAP - h, F.t, F.b - h) : F.t;
    }
    // within a chapter the note stays where it was (its controls under the pointer) as long as the part
    // stays level with it, so that the leader runs straight across from it
    const p = ui.pos;
    if (p && p.step === step && p.dock === dock && a) {
      if (dock === 'e' || dock === 'w') {
        const top = clampTo(p.bottom - h, F.t, F.b - h);
        if (a.y > top + 14 && a.y < top + h - 14) y = top;
      } else if (a.x > p.x + 20 && a.x < p.x + w - 20) x = clampTo(p.x, F.l, F.r - w);
    }
    ui.pos = { step: step, dock: dock, x: x, bottom: y + h };
    el.note.style.transform = 'translate(' + Math.round(x) + 'px,' + Math.round(y) + 'px)';
  }

  function render() {
    const count = CHAPTERS.length;
    // the step shown (a chapter or a deep dive) and the chapter it belongs to
    const sel = state.sel ? curStep() : null;
    const home = homeOf(sel);
    const idx = home ? indexOf(home.id) : -1;
    const beat = sel ? Math.max(0, Math.min(sel.beats.length - 1, state.beat)) : 0;
    const B = sel ? beatOf(sel, beat) : null;
    const free = state.free;
    const playing = state.playing;
    const prog = Math.max(0, Math.min(1, state.prog || 0));

    setText(el.count, sel ? home.n + ' / ' + count + '단계' : count + '단계');
    el.free.setAttribute('aria-pressed', free ? 'true' : 'false');
    el.iconPause.style.display = playing ? '' : 'none';
    el.iconPlay.style.display = playing ? 'none' : '';
    el.play.classList.toggle('is-on', playing);
    setText(el.playLabel, playing ? '일시 정지' : (atEnd() ? '다시 보기' : '자동 재생'));

    // layout mode: the note floats in the 3D view, or sits in the card (under the model, or beside it)
    const mode = noteMode();
    if (mode !== ui.mode) {
      ui.mode = mode;
      el.app.classList.toggle('is-sheet', mode !== 'float');
      el.app.classList.toggle('is-side', mode === 'side');
      if (mode !== 'float') el.title.after(el.note); else el.card.after(el.note);
      el.note.style.transform = '';
      ui.placed = '';
      ui.pos = null;
      ui.step = null;
    }
    el.app.style.setProperty('--st-note-w', Math.round(Math.max(300, Math.min(372, el.root.clientWidth * 0.24))) + 'px');

    el.hero.hidden = !!sel || free;
    el.card.hidden = !sel;
    // In 자유 탐색 the note and its buttons are hidden, and the card offers the way back. On a small screen
    // the sheet also shrinks to the chapter's name and that button, so that the model above it shows.
    el.guide.hidden = !(sel && free);
    el.note.hidden = !sel || free;
    el.app.classList.toggle('is-peek', mode === 'sheet' && free && !!sel);
    if (!sel) {
      setText(el.beginLabel, state.resume ? (indexOf(state.resume) + 1) + '단계부터 이어서 보기' : '투어 시작');
      el.beginFirst.hidden = !state.resume;
    }
    // The button above the note: in a deep dive the way out of it, to the beat that offered it; otherwise
    // the way back to where the reader was before a click on the model opened this chapter.
    const bk = sel && !sel.parent && state.back ? stepOf(state.back.sel) : null;
    const backKey = sel && sel.parent ? 'ret:' + sel.id : (bk ? bk.id + '.' + state.back.beat : null);
    if (backKey !== ui.back) {
      ui.back = backKey;
      el.back.hidden = !backKey;
      el.back.classList.toggle('is-ret', !!(sel && sel.parent));
      // the label is '<where> 돌아가기'; where the card's top row already names the chapter, <where> is hidden
      const to = sel && sel.parent ? '‘' + home.short + '’' + ro(home.short) : (bk ? (bk.parent ? '' : bk.n + '단계 ') + '‘' + bk.short + '’' + ro(bk.short) : '');
      if (backKey) {
        el.backLabel.replaceChildren(mk('span', 'st-back-to', to + ' '), document.createTextNode('돌아가기'));
        el.back.setAttribute('aria-label', to + ' 돌아가기');
      }
      if (sel && sel.parent) el.back.title = home.n + '. ' + home.name + ' (' + (sel.from + 1) + '번째 설명)';
      else if (bk) {
        const bh = homeOf(bk);
        el.back.title = bh.n + '. ' + bh.name + (bk.parent ? ' · 더 깊이 보기: ' + bk.name : '') + ' (' + (state.back.beat + 1) + '번째 설명)';
      }
      ui.step = null;   // the note's height changed: measure the chapter's notes again
    }
    // In the sheet under the model (a phone, a tablet held upright) the way out of a deep dive takes the
    // place of the chapter count in the card's top row, beside '더 깊이 보기 · MLP', and says only '돌아가기':
    // the sentence and its close-up then start a row higher in a sheet that has little height.
    const headBack = mode === 'sheet' && !free && !!(sel && sel.parent);
    if (headBack !== ui.headBack) {
      ui.headBack = headBack;
      if (headBack) el.cardHead.appendChild(el.back); else el.note.prepend(el.back);
      el.card.classList.toggle('has-back', headBack);
      ui.step = null;
    }
    const spot = sel ? sel.id + ':' + beat : null;
    if (sel) {
      state.resume = idx > 0 || beat > 0 || sel.parent ? home.id : state.resume;
      if (ui.step !== sel.id) {
        ui.step = sel.id;
        ui.spot = null;
        fillStep(sel);
        if (!el.note.hidden) measureBands(sel);
      }
      if (ui.spot !== spot) {
        ui.spot = spot;
        fillNote(sel, beat, B);
        // The sheet scrolls: a new beat starts with its sentence in view, so that a reader who scrolled
        // down to a close-up does not land below the next sentence.
        if (mode !== 'float') {
          const top = Math.max(0, el.say.offsetTop - 10);
          if (el.card.scrollTop > top) el.card.scrollTop = top;
        }
        ui.dotEls.forEach((d, k) => {
          d.setAttribute('aria-pressed', k === beat ? 'true' : 'false');
          if (k < beat) d.setAttribute('data-past', ''); else d.removeAttribute('data-past');
        });
        el.note.classList.remove('is-in');
        void el.note.offsetWidth;
        el.note.classList.add('is-in');
      }
      el.prev.disabled = idx === 0 && beat === 0 && !sel.parent;
      el.prev.title = beat === 0 && sel.parent ? '‘' + home.short + '’' + ro(home.short) + ' 돌아가기 (←)' : '이전 (←)';
      const last = beat === sel.beats.length - 1;
      // The last beat's button names the next chapter if the name fits beside the other controls, and says
      // only '다음 단계' if it does not (on a narrow note a long name would squeeze the round buttons). A deep
      // dive's last beat leads back to the beat that offered it.
      const onward = last && !sel.parent && idx < count - 1;
      setText(el.nextLabel, !last ? '다음' : (sel.parent ? '돌아가기' : (onward ? '다음 단계: ' + CHAPTERS[idx + 1].short : '처음으로')));
      // Squeezed, the beat dots shrink to their least width and then run over the button inside the row
      // (the row itself does not overflow), so both are checked.
      const squeezed = () => el.noteNav.scrollWidth > el.noteNav.clientWidth + 1 || el.dots.scrollWidth > el.dots.clientWidth + 1;
      if (onward && !el.note.hidden && squeezed()) setText(el.nextLabel, '다음 단계');
      el.next.title = onward ? CHAPTERS[idx + 1].n + '. ' + CHAPTERS[idx + 1].name
        : (last && sel.parent ? home.n + '. ' + home.name + '의 ' + (sel.from + 1) + '번째 설명으로 돌아가기 (→)' : '다음 (→ 또는 Space)');
    } else {
      ui.step = null;
      ui.spot = null;
      ui.pos = null;
    }

    // Bottom strip: one button per chapter; the current one fills as its beats pass (in a deep dive, up to
    // the beat that offered it).
    stepEls.forEach((s, i) => {
      const cur = i === idx;
      if (cur) s.button.setAttribute('aria-current', 'step');
      else s.button.removeAttribute('aria-current');
      const f = i < idx ? 1 : (cur ? (sel.parent ? sel.from + 1 : beat + (playing ? prog : 1)) / home.beats.length : 0);
      s.fill.style.width = Math.round(f * 100) + '%';
    });
    // On narrow screens the strip scrolls; keep the current chapter in view.
    if (idx >= 0 && idx !== shownIdx) {
      const strip = el.parts;
      const b = stepEls[idx] && stepEls[idx].button;
      if (b && strip.scrollWidth > strip.clientWidth) {
        const x = b.getBoundingClientRect().left - strip.getBoundingClientRect().left + strip.scrollLeft;
        strip.scrollTo({ left: x - (strip.clientWidth - b.offsetWidth) / 2, behavior: 'smooth' });
      }
    }
    shownIdx = idx;

    el.markers.hidden = !free;
    markerEls.forEach((b) => b.classList.toggle('is-sel', !!sel && b.getAttribute('data-marker') === sel.place));
    el.app.classList.toggle('is-hero', !el.hero.hidden);
    el.labelsBtn.setAttribute('aria-pressed', state.labelsOn ? 'true' : 'false');
    const nb = sel && !free && lm ? B : null;
    if (!nb || !ui.beat || nb.t !== ui.beat.t) ui.route = null;
    ui.beat = nb;
    ui.labelsOn = state.labelsOn;

    // the address follows the beat, so that a reload or a shared link opens the same place
    const hash = sel ? '#' + sel.id + (beat ? '.' + (beat + 1) : '') : '';
    if ((location.hash || '') !== hash) {
      try { history.replaceState(null, '', hash || location.pathname + location.search); } catch (e) { /* some browsers refuse this on file:// */ }
    }

    if (lm) {
      const st = stage(B);
      lm.sync({
        sel: state.sel,
        spot: spot,
        place: sel ? sel.place : null,
        pb: B ? B.pb : 0,
        dir: B ? B.dir : null,
        ph: B ? B.ph : 0,
        emph: B ? B.emph : null,
        view: B ? B.view : null,
        fly: state.fly,
        replay: state.replay,
        labelsOn: free,
        clip: free ? markerClip() : null,
        focus: !!sel && !free,
        autoRotate: !free,
        calm: calm.matches,
        command: state.cmd,
        room: st.room,
        dock: st.dock
      });
      // The note is placed once per beat, from where the camera will end up; after that only the leader moves.
      if (sel && mode === 'float' && !el.note.hidden) {
        const sig = spot + '|' + state.fly.n + '|' + el.root.clientWidth + 'x' + el.root.clientHeight + '|' + el.note.offsetHeight;
        if (sig !== ui.placed) {
          ui.placed = sig;
          lm.prime();
          placeNote(B, sel.id);
        }
      }
    }
  }

  // ---------- per-frame overlay: the close-up, the leader line, the names and values ----------
  const relRect = (n, root) => {
    const r = n.getBoundingClientRect();
    return { l: r.left - root.left, t: r.top - root.top, r: r.right - root.left, b: r.bottom - root.top };
  };
  const overlaps = (a, b) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t;

  function drawMech(key) {
    const cv = el.mech;
    const cw = cv.clientWidth;
    if (!cw) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(cw * dpr);
    const Hh = Math.round(cw * LH / LW * dpr);
    if (cv.width !== W || cv.height !== Hh) { cv.width = W; cv.height = Hh; }
    if (!ui.ctx) { ui.ctx = cv.getContext('2d'); ui.pen = pen(ui.ctx); }
    const ctx = ui.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, Hh);
    ctx.setTransform(W / LW, 0, 0, Hh / LH, 0, 0);
    const fn = DRAW[key];
    if (!fn) return;
    ui.pen.fade(1);
    try {
      fn(ui.pen, lm.live());
    } catch (err) {
      if (!ui.drawErr && window.console) console.error(err);
      ui.drawErr = true;
    }
  }

  function setLeader(on) {
    if (on) el.leader.removeAttribute('hidden');
    else if (!el.leader.hasAttribute('hidden')) el.leader.setAttribute('hidden', '');
  }

  // How much of the segment p→q lies inside the box S, in px (Liang–Barsky clipping).
  function lenIn(p, q, S) {
    const dx = q[0] - p[0];
    const dy = q[1] - p[1];
    let t0 = 0;
    let t1 = 1;
    const cut = (pp, qq) => {
      if (pp === 0) return qq >= 0;
      const r = qq / pp;
      if (pp < 0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
      return true;
    };
    const hit = cut(-dx, p[0] - S.l) && cut(dx, S.r - p[0]) && cut(-dy, p[1] - S.t) && cut(dy, S.b - p[1]);
    return hit ? (t1 - t0) * Math.hypot(dx, dy) : 0;
  }
  const lenPath = (pts, S) => pts.slice(1).reduce((s, q, i) => s + lenIn(pts[i], q, S), 0);
  // An SVG path through the points, with its corners rounded.
  function pathOf(pts) {
    const f = (p) => p[0].toFixed(1) + ' ' + p[1].toFixed(1);
    const toward = (c, p, r) => {
      const d = Math.hypot(p[0] - c[0], p[1] - c[1]) || 1;
      return [c[0] + (p[0] - c[0]) * r / d, c[1] + (p[1] - c[1]) * r / d];
    };
    let d = 'M' + f(pts[0]);
    for (let i = 1; i < pts.length - 1; i++) {
      const r = Math.min(8, Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) / 2, Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) / 2);
      d += 'L' + f(toward(pts[i], pts[i - 1], r)) + 'Q' + f(pts[i]) + ' ' + f(toward(pts[i], pts[i + 1], r));
    }
    return d + 'L' + f(pts[pts.length - 1]);
  }
  // Side mode: the card is at the left, so a leader level with the point would run along the subject (a
  // row of tiles, the arcs) whenever the point is not at the subject's left edge. The leader may instead
  // leave the card at the sentence's height, pass above (or below) the subject and drop onto the point:
  // the route that crosses the least of the subject, and of the other names, is taken. A straight leader
  // wins near-ties, and the route already shown keeps a margin, so the leader does not flip while the
  // camera moves.
  function sideRoute(box, S0, straight, tip, tipLabel, eye, placed) {
    // the subject itself: the camera's box less the 8 % it leaves for perspective
    const hw = (S0.r - S0.l) / 2.16;
    const hh = (S0.b - S0.t) / 2.16;
    const mx = (S0.l + S0.r) / 2;
    const my = (S0.t + S0.b) / 2;
    const S = { l: mx - hw, t: my - hh, r: mx + hw, b: my + hh };
    const tx = tipLabel ? (tipLabel.l + tipLabel.r) / 2 : tip.x;
    const opts = [['straight', straight]];
    // a point (or its name) just beside the card is reached straight
    if ((tipLabel ? tipLabel.l : tip.x) - box.r > 56) {
      const clampY = (y) => Math.max(box.t + 16, Math.min(box.b - 16, y));
      const up = clampY(Math.min(eye, S.t - 14));
      const upTo = tipLabel ? tipLabel.t : tip.y;
      if (up < upTo - 16) opts.push(['above', [[box.r, up], [tx, up], [tx, upTo]]]);
      const down = clampY(Math.max(eye, S.b + 14));
      const downTo = tipLabel ? tipLabel.b : tip.y;
      if (down > downTo + 16) opts.push(['below', [[box.r, down], [tx, down], [tx, downTo]]]);
    }
    const crossed = (pts) => placed.filter((q) => q !== tipLabel && pts.slice(1).some((p, i) => lenIn(pts[i], p, q) > 0)).length;
    // a detour is worth its length only when it saves real crossing
    const long = (pts) => pts.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]), 0);
    const base = long(straight);
    let best = opts[0];
    let bestC = Infinity;
    opts.forEach((o) => {
      // under the subject lie the token tiles and the sentence, which the box does not cover: a leader passing
      // below runs along them, while above there is only the dimmed rest of the stack
      const c = lenPath(o[1], S) + 50 * crossed(o[1]) + 0.15 * (long(o[1]) - base) + (o[0] === 'below' ? 30 : 0)
        - (o[0] === 'straight' ? 24 : 0) - (o[0] === ui.route ? 20 : 0);
      if (c < bestC) { bestC = c; best = o; }
    });
    ui.route = best[0];
    return best[1];
  }

  // Names and values are kept as a pool of nodes; a node is rewritten only when its text or class changes.
  function syncLabels(list) {
    while (ui.labels.length < list.length) {
      const n = mk('div', 'st-plabel');
      const t = mk('span', 'st-plabel-t');
      n.appendChild(t);
      el.plabels.appendChild(n);
      ui.labels.push({ n: n, t: t, text: null, cls: null, key: null, side: 'n', cur: null, row: 0, w: 0, h: 0, on: false });
    }
    ui.labels.forEach((lb, i) => {
      const d = list[i];
      if (!d) {
        if (lb.on) { lb.on = false; lb.n.style.visibility = 'hidden'; }
        lb.text = null;
        return;
      }
      if (lb.text !== d[0]) { lb.text = d[0]; lb.t.textContent = d[0]; lb.w = 0; }
      const cls = d[3] || '';
      if (lb.cls !== cls) { lb.cls = cls; lb.n.className = 'st-plabel' + (cls ? ' ' + cls : ''); lb.w = 0; }
      lb.key = d[1];
      lb.side = d[2] || 'n';
    });
  }

  // The part of the model under the pointer: its chapter and what a click does, beside the pointer.
  function updateTip() {
    const place = lm ? lm.hover : null;
    const pt = lm ? lm.hoverPt : null;
    const ch = place ? chapterOf(place) : null;
    if (!ch || !pt) {
      if (!el.tip.hidden) el.tip.hidden = true;
      ui.tip = null;
      return;
    }
    const cur = curStep();
    const here = !!cur && homeOf(cur) === ch;
    const key = ch.id + '|' + (here ? 1 : 0) + '|' + (state.free ? 1 : 0);
    if (ui.tip !== key) {
      ui.tip = key;
      setText(el.tipName, ch.n + '단계 · ' + ch.short);
      setText(el.tipHint, here ? '지금 설명하고 있는 부분입니다' : (state.free ? '누르면 이 부분을 가까이 보여 줍니다' : '누르면 이 부분의 설명으로 갑니다'));
      el.tip.hidden = false;
    }
    const W = el.root.clientWidth;
    const Hh = el.root.clientHeight;
    const w = el.tip.offsetWidth;
    const h = el.tip.offsetHeight;
    let x = pt.x + 16;
    let y = pt.y + 18;
    if (x + w > W - 8) x = pt.x - 14 - w;
    if (y + h > Hh - 8) y = pt.y - 12 - h;
    el.tip.style.transform = 'translate(' + Math.round(Math.max(4, x)) + 'px,' + Math.round(Math.max(4, y)) + 'px)';
  }

  function frame() {
    updateTip();
    const B = ui.beat;
    if (!B) {
      setLeader(false);
      ui.leader = null;
      if (ui.labels.some((l) => l.on)) syncLabels([]);
      return;
    }
    if (B.pic && !el.note.hidden) drawMech(B.pic);
    const root = el.root.getBoundingClientRect();
    const occ = [relRect(el.card, root), relRect(el.nav, root), relRect(el.tools, root), relRect(el.brand, root), relRect(el.controls, root)];
    const noteR = !el.note.hidden && ui.mode === 'float' ? relRect(el.note, root) : null;
    if (noteR) occ.push(noteR);

    // The point the note's leader goes to: on screen and not under a panel.
    const box = noteR || occ[0];
    let tip = null;
    if (!el.note.hidden && B.lead) {
      const a = lm.screenOf(B.lead, false);
      if (a === null) ui.missing[B.lead] = 1;
      if (a && a.vis && !occ.some((q) => a.x > q.l - 4 && a.x < q.r + 4 && a.y > q.t - 4 && a.y < q.b + 4)) tip = a;
    }

    // names (the beat's look) and values (its data set), in that order of priority. A name may be given the
    // seconds of the beat's clock between which it shows: the words then follow the motion they describe.
    let list = [];
    let nLook = 0;
    if (ui.labelsOn) {
      const now = lm.live().st;
      list = B.look.filter((d) => d[4] == null || (now >= d[4] && (d[5] == null || now < d[5])));
      nLook = list.length;
      if (B.data && DATA[B.data]) {
        try { list = list.concat(DATA[B.data](lm.live())); } catch (err) { if (!ui.drawErr && window.console) console.error(err); ui.drawErr = true; }
      }
    }
    syncLabels(list);
    // A label on the leader's own point is kept, and the leader then ends at that label; every other
    // label keeps clear of the point.
    const tipBox = tip ? { l: tip.x - 8, t: tip.y - 8, r: tip.x + 8, b: tip.y + 8 } : null;
    let tipLabel = null;
    const vw = root.width;
    const vh = root.height;
    // Each label tries its own side first, then the opposite side, then the other two, and is hidden
    // only if every side would cover a panel or a label already placed. A value keeps to its side, and a
    // label given several sides ('es') tries only those, in that order.
    const ORDER = { n: 'nsew', s: 'snew', e: 'ewns', w: 'wens' };
    // A label's body sits the gap g away from its point; the tick across the gap is checked as the thin
    // line it is, so that a label may sit beside a neighbour's point (the bars of a query, a key and a
    // value are only a few px apart at small sizes).
    const rectAt = (side, x, y, w, h, g) => (side === 'n' ? { l: x - w / 2, t: y - g - h, r: x + w / 2, b: y - g + 1 }
      : side === 's' ? { l: x - w / 2, t: y + g - 1, r: x + w / 2, b: y + g + h }
        : side === 'e' ? { l: x + g - 1, t: y - h / 2, r: x + g + w, b: y + h / 2 }
          : { l: x - g - w, t: y - h / 2, r: x - g + 1, b: y + h / 2 });
    const tickAt = (side, x, y, g) => (side === 'n' ? { l: x - 1, t: y - g, r: x + 1, b: y - 2 }
      : side === 's' ? { l: x - 1, t: y + 2, r: x + 1, b: y + g }
        : side === 'e' ? { l: x + 2, t: y - 1, r: x + g, b: y + 1 }
          : { l: x - g, t: y - 1, r: x - 2, b: y + 1 });
    const placed = [];
    // Order of placement: the beat's names, then highlighted values (the 73 % the beat is about), then the
    // other values, so that a crowded row drops a neighbour rather than the value the sentence names.
    const rank = (i) => (i < nLook ? 0 : /\bis-hot\b/.test(list[i][3] || '') ? 1 : 2);
    list.map((d, i) => i).filter((i) => list[i]).sort((x, y) => rank(x) - rank(y) || x - y).forEach((i) => {
      const lb = ui.labels[i];
      if (!lb.w) { lb.w = lb.t.offsetWidth; lb.h = lb.t.offsetHeight; }
      const a = lm.screenOf(lb.key, false);
      if (a === null) ui.missing[lb.key] = 1;
      const plain = /is-(num|tok|cat)/.test(lb.cls || '');
      let ok = false;
      const dot = a ? { l: a.x - 3, t: a.y - 3, r: a.x + 3, b: a.y + 3 } : null;
      // the leader's own label: on its anchor, or on another anchor at the same point (the drawn token's bar)
      const mine = !!tip && !tipLabel && !!a && (lb.key === B.lead || (Math.abs(a.x - tip.x) < 4 && Math.abs(a.y - tip.y) < 4));
      // A name keeps the side it has while that side still fits (within one beat): where its own side fits only
      // now and then, as its subject moves or the view sways, it would otherwise jump back and forth.
      const same = lb.on && !!lb.cur && lb.heldBeat === B && lb.heldKey === lb.text + '|' + lb.key;
      lb.heldBeat = null;
      if (a && a.vis && lb.w > 0 && !occ.some((o) => overlaps(dot, o))) {
        let sides = plain || lb.side.length > 1 ? lb.side : (ORDER[lb.side] || 'nsew');
        if (same && !plain && lb.side.length === 1) sides = lb.cur + sides.replace(lb.cur, '');
        // A value in a crowded row (token numbers, positions, scores) that collides with a neighbour takes a
        // second row, one label height further out, then a third, before it is hidden: at phone width the
        // values stagger and the whole row stays readable (six-digit token numbers need all three).
        const gaps = !plain ? [12] : lb.side === 'n' || lb.side === 's' ? [4, 7 + lb.h, 10 + 2 * lb.h] : [4];
        place: for (const side of sides) {
          for (const g of gaps) {
            const q = rectAt(side, a.x, a.y, lb.w, lb.h, g);
            const tk = plain ? null : tickAt(side, a.x, a.y, 12);
            if (q.l > 4 && q.t > 4 && q.r < vw - 4 && q.b < vh - 4 && !occ.some((o) => overlaps(q, o) || (tk && overlaps(tk, o))) && (mine || !tipBox || !overlaps(q, tipBox))) {
              ok = true;
              occ.push(q);
              placed.push(q);
              lb.q = q;
              if (!plain) occ.push(tk, dot);
              lb.heldBeat = B;
              lb.heldKey = lb.text + '|' + lb.key;
              if (mine) tipLabel = q;
              const row = g > 4 && plain ? g : 0;
              if (lb.cur !== side || lb.row !== row) {
                lb.cur = side;
                lb.row = row;
                lb.n.setAttribute('data-side', side);
                lb.t.style.top = row && side === 's' ? row + 'px' : '';
                lb.t.style.bottom = row && side === 'n' ? row + 'px' : '';
              }
              lb.n.style.transform = 'translate(' + a.x.toFixed(1) + 'px,' + a.y.toFixed(1) + 'px)';
              break place;
            }
          }
        }
      }
      if (ok !== lb.on) {
        lb.on = ok;
        lb.n.style.visibility = ok ? 'visible' : 'hidden';
      }
    });
    // The dim head names are one numbered set, shown all together or not at all: a phone must not show
    // ‘헤드 3’ and ‘헤드 1’ without the two between them. The lit head keeps its own name either way.
    const dims = ui.labels.filter((lb, i) => i < list.length && list[i] && /\bis-dim\b/.test(lb.cls || ''));
    if (dims.some((lb) => !lb.on) && dims.some((lb) => lb.on)) {
      dims.forEach((lb) => {
        if (!lb.on) return;
        lb.on = false;
        lb.n.style.visibility = 'hidden';
        const k = placed.indexOf(lb.q);
        if (k >= 0) placed.splice(k, 1);
      });
    }

    // The leader runs from the nearest edge of the note (or of the card holding it) to the point, or to
    // the edge of the label that sits on the point.
    ui.leader = null;
    if (tip) {
      let x2 = tip.x;
      let y2 = tip.y;
      if (tipLabel) {
        x2 = Math.max(tipLabel.l, Math.min(tipLabel.r, Math.max(box.l, Math.min(box.r, (tipLabel.l + tipLabel.r) / 2))));
        y2 = Math.max(tipLabel.t, Math.min(tipLabel.b, Math.max(box.t, Math.min(box.b, (tipLabel.t + tipLabel.b) / 2))));
      }
      const sx = Math.max(box.l, Math.min(box.r, x2));
      const sy = Math.max(box.t, Math.min(box.b, y2));
      let pts = [[sx, sy], [x2, y2]];
      const S = ui.mode === 'side' ? lm.spotBox() : null;
      if (S) {
        const sr = el.say.getBoundingClientRect();
        pts = sideRoute(box, S, pts, tip, tipLabel, (sr.top + sr.bottom) / 2 - root.top, placed);
      }
      const end = pts[pts.length - 1];
      el.leaderLine.setAttribute('d', pathOf(pts));
      el.leaderRing.setAttribute('cx', end[0].toFixed(1));
      el.leaderRing.setAttribute('cy', end[1].toFixed(1));
      el.leaderRing.style.display = tipLabel ? 'none' : '';
      el.leaderDot.setAttribute('cx', end[0].toFixed(1));
      el.leaderDot.setAttribute('cy', end[1].toFixed(1));
      ui.leader = { x1: pts[0][0], y1: pts[0][1], x2: end[0], y2: end[1], label: !!tipLabel, route: S ? ui.route : null };
    }
    setLeader(!!ui.leader);
  }

  function init() {
    el = {
      root: $('lms-root'), canvas: $('lms-canvas'), markers: $('lms-markers'), loading: $('lms-loading'), error: $('lms-error'),
      count: $('st-count'), free: $('st-free'), play: $('st-play'), iconPause: $('st-icon-pause'), iconPlay: $('st-icon-play'),
      playLabel: $('st-play-label'), restart: $('st-restart'), hero: $('st-hero'), begin: $('st-begin'), beginLabel: $('st-begin-label'),
      beginFirst: $('st-begin-first'), heroCount: $('st-hero-count'),
      card: $('st-card'), cardHead: document.querySelector('.st-card-head'), group: $('st-group'), num: $('st-num'), title: $('st-title'), brief: $('st-brief'), terms: $('st-terms'),
      io: $('st-io'), ioIn: $('st-io-in'), ioOut: $('st-io-out'), methods: $('st-methods'), methodList: $('st-method-list'),
      illus: $('st-illus'), guide: $('st-guide'), more: $('st-more'), moreText: $('st-more-text'), src: $('st-src'),
      note: $('st-note'), back: $('st-back'), backLabel: $('st-back-label'), fig: $('st-fig'), mech: $('st-mech'), say: $('st-say'),
      deep: $('st-deep'), deepTag: $('st-deep-tag'), deepLabel: $('st-deep-label'), deepN: $('st-deep-n'),
      replay: $('st-replay'), prev: $('st-prev'), dots: $('st-dots'), next: $('st-next'), nextLabel: $('st-next-label'),
      noteNav: document.querySelector('.st-note-nav'),
      leader: $('st-leader'), leaderLine: $('st-leader-line'), leaderRing: $('st-leader-ring'), leaderDot: $('st-leader-dot'),
      about: $('st-about'), aboutSrc: $('st-about-src'), modelRows: $('st-model-rows'), gloss: $('st-gloss'), glossList: $('st-gloss-list'),
      parts: $('st-parts'), app: document.querySelector('.st-app'), top: document.querySelector('.st-top'),
      brand: document.querySelector('.st-brand'), controls: document.querySelector('.st-controls'), nav: document.querySelector('.st-nav'),
      tools: $('st-tools'), zoomIn: $('st-zoom-in'), zoomOut: $('st-zoom-out'), home: $('st-home'),
      labelsBtn: $('st-labels-btn'), plabels: $('st-plabels'), tip: $('st-tip'), tipName: $('st-tip-name'), tipHint: $('st-tip-hint')
    };
    const num = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    setText(el.heroCount, String(CHAPTERS.length));

    // "근거와 한계": the method each program uses for each step, and every source in the order the chapters first
    // use them
    FLOWS.forEach((m) => {
      const tr = mk('tr');
      const th = mk('th', null, m[0]);
      th.scope = 'row';
      tr.appendChild(th);
      [m[1], m[2]].forEach((v) => tr.appendChild(mk('td', null, v)));
      el.modelRows.appendChild(tr);
    });
    // every step in reading order: each chapter, then the deep dives it offers
    const steps = [];
    CHAPTERS.forEach((p) => { steps.push(p); DEEP.forEach((d) => { if (d.parent === p.id) steps.push(d); }); });
    const seen = [];
    steps.forEach((p) => p.src.forEach((k) => { if (seen.indexOf(k) < 0) seen.push(k); }));
    Object.keys(SOURCES).forEach((k) => { if (seen.indexOf(k) < 0) seen.push(k); });
    seen.forEach((k) => {
      const li = mk('li');
      li.appendChild(link(SOURCES[k][0], SOURCES[k][1]));
      el.aboutSrc.appendChild(li);
    });
    // "용어 모음": every term, in the order the steps introduce them; a term the tour itself introduces is
    // listed with its chapter even where a deep dive met it first. Its button opens the beat that
    // introduces it.
    const inTour = {};
    CHAPTERS.forEach((p) => (p.terms || []).forEach((t) => { inTour[t[0]] = true; }));
    steps.forEach((p) => (p.terms || []).forEach((t) => {
      if (p.parent && inTour[t[0]]) return;
      const d = mk('div');
      const dt = mk('dt', null, t[0]);
      const b = mk('button', null, p.parent ? homeOf(p).n + '. 더 깊이 보기: ' + p.short : p.n + '. ' + p.short);
      b.type = 'button';
      const k = Math.max(0, p.beats.findIndex((x) => x.t.indexOf('**' + t[0] + '**') >= 0));
      b.addEventListener('click', () => { el.gloss.close(); go(p.id, k); });
      dt.appendChild(b);
      d.append(dt, mk('dd', null, t[1]));
      el.glossList.appendChild(d);
    }));
    // Dialogs pause autoplay while they are open.
    let wasPlaying = false;
    const dialogs = [el.about, el.gloss];
    document.querySelectorAll('[data-open]').forEach((b) => b.addEventListener('click', () => {
      const d = $(b.getAttribute('data-open'));
      if (!d) return;
      wasPlaying = wasPlaying || state.playing;
      if (state.playing) setState({ playing: false });
      if (d.showModal) d.showModal(); else d.setAttribute('open', '');
    }));
    dialogs.forEach((d) => {
      d.querySelector('[data-close]').addEventListener('click', () => { if (d.close) d.close(); else d.removeAttribute('open'); });
      d.addEventListener('click', (e) => { if (e.target === d && d.close) d.close(); });
      d.addEventListener('close', () => { if (wasPlaying && !dialogs.some((x) => x.open)) { wasPlaying = false; setState({ playing: true }); } });
    });
    window.addEventListener('resize', render);

    // Bottom strip: one button per chapter (number, short name, and a track that fills as its beats pass),
    // as wide as the chapter is long.
    // The first chapter of each group carries the group's name above it, so that the strip also reads as the
    // five things the workflow does.
    CHAPTERS.forEach((p, i) => {
      const button = mk('button', 'st-chap');
      button.type = 'button';
      button.title = p.n + '. ' + p.name;
      button.setAttribute('aria-label', p.group + ' · ' + p.n + '단계: ' + p.short);
      button.style.flex = p.beats.length + ' 1 0px';
      const first = i === 0 || CHAPTERS[i - 1].group !== p.group;
      if (first) button.classList.add('is-first');
      const track = mk('span', 'st-track');
      const fill = mk('span', 'st-fill');
      track.appendChild(fill);
      button.append(mk('span', 'st-chap-g', first ? p.group : ''), mk('span', 'st-chap-n', String(p.n)), mk('span', 'st-chap-name', p.short), track);
      button.addEventListener('click', () => go(p.id, 0));
      el.parts.appendChild(button);
      stepEls[p.n - 1] = { button: button, fill: fill };
    });

    // Free-mode markers, numbered as the chapters they open.
    markerEls = PARTS.map((r) => {
      const ch = CHAPTERS[indexOf(r[3])];
      const b = mk('button', 'lms-marker');
      b.type = 'button';
      b.setAttribute('data-marker', r[0]);
      b.setAttribute('aria-label', ch.n + '. ' + r[2]);
      b.append(mk('span', 'lms-marker-n', String(ch.n)), mk('span', 'lms-marker-label', r[1]));
      b.addEventListener('click', () => scenePick(r[0]));
      el.markers.appendChild(b);
      return b;
    });

    // The top bar wraps to two rows on narrow screens and the strip's height varies; the card and
    // intro are placed between them.
    const app = el.app;
    const syncBars = () => {
      app.style.setProperty('--st-top-h', el.top.offsetHeight + 'px');
      app.style.setProperty('--st-nav-h', el.nav.offsetHeight + 'px');
    };
    syncBars();
    if (window.ResizeObserver) {
      const ro2 = new ResizeObserver(() => { syncBars(); render(); });
      ro2.observe(el.top);
      ro2.observe(el.nav);
      ro2.observe(el.card);
    } else window.addEventListener('resize', syncBars);

    el.free.addEventListener('click', H.free);
    el.guide.addEventListener('click', () => { if (state.free) H.free(); });
    el.play.addEventListener('click', H.play);
    el.restart.addEventListener('click', H.restart);
    el.begin.addEventListener('click', () => { if (state.resume) go(state.resume, 0); else H.begin(false); });
    el.beginFirst.addEventListener('click', () => { state.resume = null; H.begin(false); });
    el.back.addEventListener('click', H.back);
    el.deep.addEventListener('click', H.deep);
    el.prev.addEventListener('click', H.prev);
    el.next.addEventListener('click', H.next);
    el.replay.addEventListener('click', H.replay);
    el.zoomIn.addEventListener('click', () => H.zoom(1));
    el.zoomOut.addEventListener('click', () => H.zoom(-1));
    el.home.addEventListener('click', H.home);
    el.labelsBtn.addEventListener('click', H.toggleLabels);
    // Keyboard: → / PageDown / Space next, ← / PageUp back, + / − zoom, R returns to the guided view.
    // Key codes also work with a Korean input method.
    document.addEventListener('keydown', (e) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || dialogs.some((d) => d.open)) return;
      const t = e.target;
      if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      const onControl = t && /^(BUTTON|A|SUMMARY)$/.test(t.tagName);
      if (e.key === 'ArrowRight' || e.key === 'PageDown' || (e.key === ' ' && !onControl)) H.next();
      else if (e.key === 'ArrowLeft' || e.key === 'PageUp') H.prev();
      else if (e.key === '+' || e.key === '=' || e.code === 'NumpadAdd') H.zoom(1);
      else if (e.key === '-' || e.key === '_' || e.code === 'NumpadSubtract') H.zoom(-1);
      else if (e.code === 'KeyR' || e.key === 'r' || e.key === 'R') H.home();
      else return;
      e.preventDefault();
    });

    if (!window.THREE) {
      sceneError = '3D 엔진을 불러오지 못했습니다. 페이지를 새로 고쳐 보세요.';
    } else {
      try {
        lm = createLmScene(el.canvas, el.root, scenePick);
        lm.markerEls = markerEls;
        lm.onFrame = frame;
      } catch (err) {
        if (window.console) console.error(err);
        lm = null;
        sceneError = '이 브라우저에서 WebGL을 시작할 수 없어 3D 모델을 표시하지 못했습니다.';
      }
    }
    el.loading.hidden = true;
    if (sceneError) {
      el.error.textContent = sceneError;
      el.error.hidden = false;
    }

    // A link to a chapter or a deep dive (#id or #id.beat) opens it directly, also when it is followed on
    // the open page (a link pasted into the address bar changes only the hash, and the page does not
    // reload). The page's own address updates use replaceState, which fires no hashchange.
    const openHash = () => {
      const m = /^#([A-Za-z]+)(?:\.(\d+))?$/.exec(location.hash || '');
      if (!m || !stepOf(m[1])) return false;
      go(m[1], m[2] ? Number(m[2]) - 1 : 0);
      return true;
    };
    window.addEventListener('hashchange', openHash);
    if (!openHash()) render();
    setInterval(tick, 200);
  }

  // Hook for automated checks and the console.
  window.lmStory = {
    ids: () => CHAPTERS.map((p) => p.id),
    // the deep dives: [id, the chapter and beat (from 0) that offers it, number of beats]
    deeps: () => DEEP.map((d) => [d.id, d.parent, d.from, d.beats.length]),
    state: () => {
      const ch = curStep();
      return { sel: state.sel, beat: state.beat, beats: ch ? ch.beats.length : 0, prog: state.prog, playing: state.playing, free: state.free, mode: ui.mode, ready: !!lm, error: sceneError, back: state.back ? state.back.sel + '.' + (state.back.beat + 1) : null, home: ch ? homeOf(ch).id : null, deep: !!(ch && ch.parent) };
    },
    begin: () => H.begin(false),
    play: () => H.play(),
    free: () => H.free(),
    restart: () => H.restart(),
    prev: () => H.prev(),
    next: () => H.next(),
    back: () => H.back(),
    // the deep dive the beat offers (as its button does), and the way out of one
    deep: () => H.deep(),
    ret: () => H.ret(),
    replay: () => H.replay(),
    // a chapter or deep dive id (and beat) opens it, as the strip or a link does
    pick: (id, beat) => go(id, beat),
    // a place, as a click on that part of the 3D model or on its marker sends it
    click: (place) => scenePick(place),
    beat: (k) => H.beat(k),
    advance: (sec) => { if (lm) lm.advance(sec); },
    // hold the model's clocks between frames (advance still moves them), for pictures of an exact instant
    freeze: (on) => { if (lm) lm.frozen = !!on; },
    zoom: (d) => H.zoom(d),
    home: () => H.home(),
    toggleLabels: () => H.toggleLabels(),
    // the part under a point of the 3D view (px from its top left), as the mouse would hover it
    hoverAt: (x, y) => { if (lm) lm.hoverAt(x, y); },
    // Where an anchor is on screen this frame, for checks.
    at: (key) => (lm ? lm.screenOf(key, false) : null),
    // What the overlay shows right now, for checks: the note, the leader, the labels wanted and shown.
    detail: () => {
      const root = el.root.getBoundingClientRect();
      const r = el.note.hidden ? null : relRect(el.note, root);
      const tr = el.tip.hidden ? null : relRect(el.tip, root);
      return {
        beat: state.beat, pic: ui.beat ? ui.beat.pic : null, drawError: ui.drawErr, mode: ui.mode, dock: ui.pos ? ui.pos.dock : null, dockWhy: ui.dockWhy || null,
        note: r ? [Math.round(r.l), Math.round(r.t), Math.round(r.r), Math.round(r.b)] : null,
        leader: ui.leader ? [Math.round(ui.leader.x1), Math.round(ui.leader.y1), Math.round(ui.leader.x2), Math.round(ui.leader.y2)] : null,
        leaderLen: ui.leader ? Math.round(Math.hypot(ui.leader.x2 - ui.leader.x1, ui.leader.y2 - ui.leader.y1)) : null,
        route: ui.leader ? ui.leader.route : null,
        spot: lm && lm.spotBox() ? ['l', 't', 'r', 'b'].map((k) => Math.round(lm.spotBox()[k])) : null,
        labels: ui.labels.filter((l) => l.on).map((l) => l.text),
        hidden: ui.labels.filter((l) => l.text !== null && !l.on).map((l) => l.text),
        missing: Object.keys(ui.missing),
        manual: !!(lm && lm.manual),
        back: el.back.hidden ? null : el.backLabel.textContent,
        deep: el.deep.hidden ? null : el.deepLabel.textContent + ' · ' + el.deepN.textContent,
        next: el.nextLabel.textContent,
        hover: lm ? lm.hover : null,
        tip: tr ? [el.tipName.textContent, el.tipHint.textContent, Math.round(tr.l), Math.round(tr.t)] : null
      };
    }
  };

  // three.js is inlined after this script, so start once the whole document has been parsed.
  document.addEventListener('DOMContentLoaded', init);
})();
</script>
<script>
/* three.js r149 (three@0.149.0/build/three.min.js), MIT License, https://github.com/mrdoob/three.js */
/*@@THREE_JS@@*/
</script>
</body>
</html>
