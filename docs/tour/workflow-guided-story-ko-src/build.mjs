// Usage: node build.mjs <three.min.js> [out.html]
// Joins parts/* in name order, syntax-checks the page script, checks the content against the scene
// (directors, views, emphasis sets, close-ups, value sets), writes the static text version of the
// steps (shown without JavaScript and in print) at its marker, inlines three.js r149 at its marker,
// and writes ../workflow-guided-story-ko.html (or out.html).
// three.min.js r149 is not kept in the repository: take it from the three@0.149.0 package (build/three.min.js);
// its SHA-256 is checked below.
import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const here = dirname(fileURLToPath(import.meta.url));
const [threePath, outArg] = process.argv.slice(2);
if (!threePath) throw new Error('usage: node build.mjs <three.min.js> [out.html]');
const outPath = outArg || join(here, '..', 'workflow-guided-story-ko.html');
const EXPECTED = '8a5f7249903b54d30f79f708699d2fed2d6a1d0741a4cd41377d1f01bb5a2271'; // three@0.149.0/build/three.min.js
const MARK = '/*@@THREE_JS@@*/';
const STATIC = '<!--@@STATIC@@-->';

const partsDir = join(here, 'parts');
const names = readdirSync(partsDir).filter((f) => /\.(html|js)$/.test(f)).sort();
let page = names.map((f) => readFileSync(join(partsDir, f), 'utf8')).join('');

// Syntax-check the main script (the first <script> block) with line numbers relative to the page.
const open = page.indexOf('<script>');
const close = page.indexOf('</script>', open);
const src = page.slice(open + 8, close);
const lineOffset = page.slice(0, open).split('\n').length - 1;
try {
  new vm.Script(src, { filename: 'page-main.js', lineOffset: lineOffset });
} catch (err) {
  console.error('script syntax error: ' + err.message + '\n' + (err.stack || '').split('\n').slice(0, 4).join('\n'));
  process.exit(1);
}

// The content parts (18-data.js: the running example, whose numbers the text quotes; 2x-*.js: the text and
// the deep dives) are plain data and pure helpers, so they can be evaluated here.
const contentSrc = names.filter((f) => /^(18|2\d)-.*\.js$/.test(f)).map((f) => readFileSync(join(partsDir, f), 'utf8')).join('\n');
const content = vm.runInNewContext('(function () {' + contentSrc +
  '\nreturn { G: G, CHAPTERS: CHAPTERS, DEEP: DEEP, PARTS: PARTS, SOURCES: SOURCES, FLOWS: FLOWS };})()');
const { CHAPTERS, DEEP, PARTS, SOURCES, FLOWS } = content;
// every step a reader can be in: the chapters of the tour and the deep dives they offer
const STEPS = CHAPTERS.concat(DEEP);

// Names the scene and the story define, read from the source: a beat may only use these.
const block = (startRe, text) => {
  const m = startRe.exec(text);
  if (!m) throw new Error('block not found: ' + startRe);
  let depth = 0;
  for (let i = m.index + m[0].length - 1; i < text.length; i++) {
    if (text[i] === '{') depth++;
    else if (text[i] === '}' && --depth === 0) return text.slice(m.index + m[0].length, i);
  }
  throw new Error('block not closed: ' + startRe);
};
const keysOf = (body, indent) => {
  const out = new Set();
  const re = new RegExp('^' + indent + '([A-Za-z_][A-Za-z0-9_]*)\\s*(?::|\\()', 'gm');
  let m;
  while ((m = re.exec(body))) out.add(m[1]);
  return out;
};
const DIRS = keysOf(block(/const DIRECT = \{/, src), '      ');
const VIEWS = keysOf(block(/const VIEWS = \{/, src), '      ');
const EMPH = keysOf(block(/const EMPH = \{/, src), '      ');
const DRAW = keysOf(block(/const DRAW = \{/, src), '    ');
const DATA = keysOf(block(/const DATA = \{/, src), '    ');
// The anchors the scene defines: named outright, in the list of the levels' anchors, or built from a stem and a
// number ('fpS' + s, 'L' + k + 'e'). A note or a word pinned to the model may only point at one of these.
const ANCHORS = new Set();
for (const m of src.matchAll(/anc(?:Fn)?\('([A-Za-z0-9]+)'\s*[,+]/g)) ANCHORS.add(m[1]);
for (const m of src.matchAll(/\[([^\]]+)\]\.forEach\(\(key, k\) => anc\(key/g)) m[1].split(',').forEach((k) => ANCHORS.add(k.trim().replace(/'/g, '')));
for (const m of src.matchAll(/anc(?:Fn)?\('([A-Za-z0-9]+)' \+ [ks](?: \+ '([a-z])')?/g)) for (let i = 0; i < 9; i++) ANCHORS.add(m[1] + i + (m[2] || ''));

const problems = [];
const ids = new Set();
const usedPics = new Set();
const usedData = new Set();
const offered = new Map();
STEPS.forEach((s) => {
  const dive = DEEP.includes(s);
  if (ids.has(s.id)) problems.push('duplicate step id ' + s.id);
  ids.add(s.id);
  if (!content.G.includes(s.group)) problems.push(s.id + ': unknown group' + (dive ? ' (no beat offers this deep dive)' : ''));
  if (!s.brief || !s.name) problems.push(s.id + ': no title or brief');
  if (dive && (!s.label || !s.short)) problems.push(s.id + ': a deep dive needs a label and a short name');
  (s.src || []).forEach((k) => { if (!SOURCES[k]) problems.push(s.id + ': unknown source ' + k); });
  if (!s.beats || !s.beats.length) problems.push(s.id + ': no beats');
  if (!dive && s.io !== null && !(Array.isArray(s.io) && s.io.length === 2 && s.io[0] && s.io[1])) problems.push(s.id + ': io must be [what goes in, what comes out] or null');
  if (s.methods && !s.methods.every((m) => Array.isArray(m) && m.length === 2 && m[0] && m[1])) problems.push(s.id + ': methods must be [what is chosen, the choices] pairs');
  // No result of the invented example may be quoted as a value in nm: it reads as a measured accuracy. The only
  // nm figures the text may hold are settings and sizes of the program (the allowed list below).
  const NM_OK = ['0.5 nm', '5 nm', '25 nm', '100 nm', '1 nm', '1.4 nm', '2.8 nm'];
  [s.brief, s.note].concat((s.beats || []).map((b) => b.t)).filter(Boolean).forEach((text) => {
    (text.match(/\d[\d.,]* nm/g) || []).forEach((v) => { if (!NM_OK.includes(v)) problems.push(s.id + ': "' + v + '" in the text: a result of the example must not be quoted in nm'); });
  });
  (s.beats || []).forEach((b, i) => {
    const where = s.id + ' beat ' + (i + 1);
    if (b.deep) {
      // a chapter's beat offers a deep dive; a deep dive offers none (one level of branches)
      if (dive) problems.push(where + ': a deep dive cannot offer another one');
      else if (!DEEP.some((d) => d.id === b.deep)) problems.push(where + ': unknown deep dive ' + b.deep);
      else if (offered.has(b.deep)) problems.push(where + ': deep dive ' + b.deep + ' is already offered by ' + offered.get(b.deep));
      else offered.set(b.deep, where);
    }
    const dir = b.dir || s.dir;
    const view = b.view || s.view;
    const emph = b.emph || s.emph;
    if (!b.t) problems.push(where + ': no text');
    else {
      // at most one key phrase per beat, and every marker closed
      const marks = b.t.split('==').length - 1;
      if (marks % 2 || marks > 2) problems.push(where + ': ' + (marks % 2 ? 'unclosed ==' : 'more than one key phrase'));
      if ((b.t.split('**').length - 1) % 2) problems.push(where + ': unclosed **');
    }
    if (!b.at) problems.push(where + ': no anchor');
    else if (!ANCHORS.has(b.at)) problems.push(where + ': unknown anchor ' + b.at);
    (b.look || []).forEach((l) => { if (!ANCHORS.has(l[1])) problems.push(where + ': a word is pinned to an unknown anchor ' + l[1]); });
    if (!DIRS.has(dir)) problems.push(where + ': unknown director ' + dir);
    if (!VIEWS.has(view)) problems.push(where + ': unknown view ' + view);
    if (emph !== 'all' && !EMPH.has(emph)) problems.push(where + ': unknown emphasis set ' + emph);
    if (b.pic) { usedPics.add(b.pic); if (!DRAW.has(b.pic)) problems.push(where + ': unknown close-up ' + b.pic); }
    if (b.data) { usedData.add(b.data); if (!DATA.has(b.data)) problems.push(where + ': unknown value set ' + b.data); }
  });
});
PARTS.forEach((r) => {
  const ch = CHAPTERS.find((s) => s.id === r[3]);
  if (!ch) problems.push('free-mode place ' + r[0] + ' points at an unknown step ' + r[3]);
  // a click on a part opens the chapter about that part: one chapter per place
  else if (ch.place !== r[0]) problems.push('free-mode place ' + r[0] + ' opens ' + r[3] + ', whose place is ' + ch.place);
});
const placesSeen = new Set();
CHAPTERS.forEach((s) => {
  if (!s.place) return;
  if (placesSeen.has(s.place)) problems.push('two chapters describe the place ' + s.place);
  placesSeen.add(s.place);
});
DEEP.forEach((d) => {
  if (!offered.has(d.id)) problems.push('deep dive ' + d.id + ' is not offered by any beat');
  else if (!CHAPTERS.some((s) => s.id === d.parent)) problems.push('deep dive ' + d.id + ': unknown chapter ' + d.parent);
});
if (!/^[A-Za-z]+$/.test([...ids].join(''))) problems.push('step ids must be letters only (the #id.beat links)');
DRAW.forEach((k) => { if (!usedPics.has(k)) problems.push('close-up ' + k + ' is not used by any beat'); });
DATA.forEach((k) => { if (!usedData.has(k)) problems.push('value set ' + k + ' is not used by any beat'); });
Object.keys(SOURCES).forEach((k) => {
  if (!STEPS.some((s) => (s.src || []).includes(k))) problems.push('source ' + k + ' is not used');
});
if (problems.length) {
  console.error('content problems:\n  ' + problems.join('\n  '));
  process.exit(1);
}

// The static text version: every step's title, brief, sentences, terms, extra reading and sources,
// then the table of real model sizes.
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const rich = (s) => esc(s).replace(/==(.+?)==/g, '<mark>$1</mark>').replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
const paras = (m) => (Array.isArray(m) ? m : [m]).filter(Boolean);
const numFmt = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
// A chapter's deep dives follow it inside its article, each after the beat that offers it is named.
const ORD = ['첫', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉', '열'];
const body = (s) => {
  let h = '<ol>\n';
  s.beats.forEach((b) => { h += '<li>' + rich(b.t) + '</li>\n'; });
  h += '</ol>\n';
  if (s.terms && s.terms.length) h += '<dl>\n' + s.terms.map((t) => '<dt>' + esc(t[0]) + '</dt><dd>' + esc(t[1]) + '</dd>').join('\n') + '\n</dl>\n';
  paras(s.more).forEach((m) => { h += '<p class="sx-more">' + rich(m) + '</p>\n'; });
  if (s.links) h += '<ul class="sx-more">\n' + s.links.map((l) => '<li><a href="' + esc(l[1]) + '">' + esc(l[0]) + '</a></li>').join('\n') + '\n</ul>\n';
  if (s.src && s.src.length) h += '<p class="sx-src">출처: ' + s.src.map((k) => '<a href="' + esc(SOURCES[k][1]) + '">' + esc(SOURCES[k][0]) + '</a>').join(' · ') + '</p>\n';
  return h;
};
let html = '';
content.G.forEach((g) => {
  const steps = CHAPTERS.filter((s) => s.group === g);
  if (!steps.length) return;
  html += '<section class="sx-part">\n<h2>' + esc(g) + '</h2>\n';
  steps.forEach((s) => {
    html += '<article class="sx-step">\n<h3>' + s.n + '. ' + esc(s.name) + '</h3>\n<p>' + rich(s.brief) + '</p>\n';
    if (s.io) html += '<p class="sx-io"><strong>입력</strong> ' + esc(s.io[0]) + ' → <strong>결과</strong> ' + esc(s.io[1]) + '</p>\n';
    if (s.methods) html += '<p class="sx-io"><strong>이 단계에서 고를 수 있는 방법</strong> ' + s.methods.map((m) => esc(m[0]) + ': ' + esc(m[1])).join(' / ') + '</p>\n';
    html += body(s);
    DEEP.filter((d) => d.parent === s.id).forEach((d) => {
      html += '<section class="sx-deep">\n<p class="sx-deep-tag">' + (d.method ? '방법 자세히 보기' : '더 깊이 보기') + ' · ' + esc(d.label) + ' (' + ORD[d.from] + ' 번째 설명에서)</p>\n<h4>' + esc(d.name) + '</h4>\n<p>' + rich(d.brief) + '</p>\n' + body(d) + '</section>\n';
    });
    html += '</article>\n';
  });
  html += '</section>\n';
});
html += ['<section class="sx-part">',
  '<h2>단계와, 프로그램마다 쓰는 방법</h2>',
  '<p>단계는 두 프로그램이 같고, 일부 단계에서 쓰는 방법이 다릅니다. 3D 모델의 그림은 설명을 위해 만든 예를 그린 것이며 실제 데이터의 측정 결과가 아닙니다.</p>',
  '<table>',
  '<thead><tr><th>단계</th><th>MaskReg</th><th>연구용 앱과 노트북</th></tr></thead>',
  '<tbody>'].join('\n') + '\n';
FLOWS.forEach((m) => {
  html += '<tr><th>' + esc(m[0]) + '</th><td>' + esc(m[1]) + '</td><td>' + esc(m[2]) + '</td></tr>\n';
});
html += ['</tbody>',
  '</table>',
  '</section>'].join('\n') + '\n';
if (page.split(STATIC).length !== 2) throw new Error('marker ' + STATIC + ' must appear exactly once');
page = page.replace(STATIC, () => html);

const libBytes = readFileSync(threePath);
const sha = createHash('sha256').update(libBytes).digest('hex');
if (sha !== EXPECTED) throw new Error('three.min.js hash mismatch: ' + sha);
const lib = libBytes.toString('utf8');
if (page.split(MARK).length !== 2) throw new Error('marker must appear exactly once');
if (/<\/script/i.test(lib)) throw new Error('three.min.js contains </script and cannot be inlined');

const out = page.replace(MARK, () => lib);
writeFileSync(outPath, out);
const beats = CHAPTERS.reduce((n, s) => n + s.beats.length, 0);
const deepBeats = DEEP.reduce((n, s) => n + s.beats.length, 0);
console.log('wrote ' + outPath + ' (' + Buffer.byteLength(out) + ' bytes; ' + CHAPTERS.length + ' steps, ' + beats + ' beats; ' +
  DEEP.length + ' deep dives, ' + deepBeats + ' beats; script ' + src.split('\n').length + ' lines)');
