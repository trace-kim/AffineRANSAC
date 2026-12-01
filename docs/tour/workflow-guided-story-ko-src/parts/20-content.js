  // ---------- content ----------
  // Plain data and pure helpers only: the build evaluates the 18 and 2x parts on their own to check them and
  // to write the static text version. In text, **…** marks a term where it is introduced, and ==…== the one
  // phrase of a beat the reader should hold on to (at most one per beat).
  // No result of the running example is quoted in nm (18-data.js says why); the numbers in the text are
  // settings and sizes of the program, and counts of what the model draws.
  const FONT = "'Pretendard','Apple SD Gothic Neo','Malgun Gothic','맑은 고딕','Noto Sans KR',system-ui,sans-serif";

  // Sources: [label, url]. The repository's own documents are linked relative to this page (docs/tour/).
  const SOURCES = {
    spec: ['사양서(docs/SPEC.md): 좌표계, 입력, 처리 단계, 좌표 보정 방법', '../SPEC.md'],
    decisions: ['결정 기록(docs/DECISIONS.md): 동작이 바뀐 내용과 이유', '../DECISIONS.md'],
    open: ['미결 사항과 알려진 문제(docs/OPEN.md)', '../OPEN.md'],
    klayout: ['KLayout: 레이아웃 뷰어·편집기와 Python 모듈(klayout.db)', 'https://www.klayout.de/'],
    otsu: ['Otsu, “A Threshold Selection Method from Gray-Level Histograms”, IEEE Trans. SMC, 1979', 'https://doi.org/10.1109/TSMC.1979.4310076'],
    rof: ['Rudin·Osher·Fatemi, “Nonlinear total variation based noise removal algorithms”, Physica D, 1992', 'https://doi.org/10.1016/0167-2789(92)90242-F'],
    chambolle: ['Chambolle, “An Algorithm for Total Variation Minimization and Applications”, J. Math. Imaging Vis., 2004', 'https://doi.org/10.1023/B:JMIV.0000011325.36760.1e'],
    nlm: ['Buades·Coll·Morel, “A non-local algorithm for image denoising”, CVPR, 2005', 'https://doi.org/10.1109/CVPR.2005.38'],
    keys: ['Keys, “Cubic convolution interpolation for digital image processing”, IEEE Trans. ASSP, 1981', 'https://doi.org/10.1109/TASSP.1981.1163711'],
    pizer: ['Pizer 외, “Adaptive histogram equalization and its variations”, CVGIP, 1987', 'https://doi.org/10.1016/S0734-189X(87)80186-X'],
    chamfer: ['Borgefors, “Hierarchical chamfer matching: a parametric edge matching algorithm”, IEEE TPAMI, 1988', 'https://doi.org/10.1109/34.9107'],
    ransac81: ['Fischler·Bolles, “Random sample consensus”, Communications of the ACM, 1981', 'https://doi.org/10.1145/358669.358692'],
    lomb: ['Lomb, “Least-squares frequency analysis of unequally spaced data”, Astrophysics and Space Science, 1976', 'https://doi.org/10.1007/BF00648343'],
    scargle: ['Scargle, “Studies in astronomical time series analysis. II”, Astrophysical Journal, 1982', 'https://doi.org/10.1086/160554']
  };

  // The steps, and the method each program uses for them (spec, "Release app MaskReg" and the notebook flow).
  // Shown in "근거와 한계" and in the static text: [step, MaskReg, the research app and notebooks].
  const FLOWS = [
    ['패턴의 윤곽선과 중심', '컨택홀, 윤곽선(스티칭까지), 가로 방향 라인 앤드 스페이스', '컨택홀'],
    ['스티칭', '방법 네 가지 중 선택 (기본: 모든 겹침을 한꺼번에)', '같은 네 가지'],
    ['이미지 안의 왜곡 보정', '선택 사항 (기본: 끔)', '보정한 결과를 따로 계산해 비교'],
    ['설계와 매칭', '스티칭한 위치에서 이미지별로', '이미지를 기록된 위치에 놓은 상태에서'],
    ['좌표 보정', '이동 창 아핀 (창 하나를 모든 스트라이프에 걸쳐, 또는 스트라이프마다 따로)', '스트라이프별 드리프트 보정 뒤 RANSAC 전역 아핀 (이동 창 아핀은 비교용)'],
    ['보고하는 오차', '이동 창 아핀을 적용하고 남은 차이', 'RANSAC 아핀을 적용하고 남은 차이']
  ];

  // A beat whose motion is the point plays it again after a rest, so that a reader who read the sentence first
  // still sees it: the seconds the motion takes, by 'director.phase' (33-direct.js), and the rest after it.
  const LOOP_REST = 3.5;
  const LOOPS = {
    'acquire.order': 6, 'acquire.recorded': 3.2,
    'detect.band': 3.6, 'detect.edge': 7, 'detect.otsu': 3.2, 'detect.flatten': 5.6, 'detect.denoise': 5.6,
    'detect.upscale': 2.6, 'detect.normals': 9, 'detect.mid': 4.2, 'detect.thresh': 4.2, 'detect.isolated': 3.4,
    'detect.patStitch': 6, 'detect.hls': 5,
    'overlap.drop': 3, 'overlap.slip': 2.6, 'overlap.slipSolve': 3, 'overlap.orderFirst': 5.6, 'overlap.byImage': 8.6,
    'stitch.tug': 4.4, 'stitch.solve': 3.6, 'stitch.gauge': 6.2, 'stitch.models': 7.8, 'stitch.bending': 3.4,
    'stitch.gaugeFix': 4, 'stitch.stack': 4, 'stitch.unwarp': 3,
    'design.fracture': 4.2, 'match.merge': 2.8,
    'calib.sweepAll': 8.8, 'calib.sweepStripes': 9.6, 'calib.altDrift': 5.4, 'calib.altRansac': 13.6,
    'calib.iterate': 13.6, 'calib.winFit': 3.2, 'calib.winApply': 3, 'calib.winStep': 7.2, 'calib.winStripes': 9.4,
    'calib.rows': 5, 'calib.subtract': 4, 'calib.restitch': 2.6, 'calib.sample': 2.6, 'calib.apply': 3.2, 'calib.applyB': 3.2,
    'report.grid': 1.8
  };

  // The tour. One chapter per level of the 3D model, in the order the data passes them (bottom to top),
  // so that a click on a level opens the chapter about it. A chapter is a step: what has to be done. Where a
  // step can be done in several ways, the chapter tells it with the method MaskReg uses by default, says so,
  // names the others in `methods`, and offers them as deep dives. Every chapter is told the same way: what is
  // in the way, what the step does about it, what there is afterwards. Two contacts are followed: A, which
  // two images share, and B, which the example made far off.
  //   beat: t   one idea in one or two sentences, shown in a note inside the 3D view beside the part it
  //             describes; at: the anchor the note is placed beside;
  //         side  the side of the subject the note takes ('e', 'n', 'w') instead of the one the layout chooses;
  //         view / dir / ph / emph   camera view, director, phase and emphasis set (default: the chapter's);
  //         look  words pinned to the model, right where the motion is: [text, anchor, side, class, from, to]
  //               (class, and the seconds of the beat's clock between which it shows, are optional);
  //         data: a set of live values (DATA); pic / pb  a close-up drawn in the note where the 3D model
  //         cannot show the idea, and its stage; deep  the deep dive (DEEP) this beat offers.
  //   brief: why the step is there and what it does, shown in the card through the whole chapter;
  //   io: [what goes in, what comes out], shown under the brief; methods: [what is chosen, the ways there are];
  //   note: what is illustrative; terms: [term, definition]; more: details behind 자세히; src: keys of SOURCES;
  //   place: the level.
  const G = ['들어가며', '이미지에서 좌표로', '이미지 잇기', '설계와 비교', '좌표 보정', '결과', '정리'];
  const CHAPTERS = [
    // ---------- 들어가며 ----------
    { id: 'intro', short: '측정 대상', group: G[0], name: '패턴이 설계 위치에서 벗어난 양을 패턴마다 구합니다',
      brief: '포토마스크의 패턴은 설계 데이터가 정한 위치에 만들어져야 하지만, 실제로는 nm 단위로 벗어납니다. 이 투어는 측정 프로그램 MaskReg가 SEM 이미지에서 그 벗어난 양을 구하는 과정을 단계 순서대로 설명합니다.',
      io: ['겹치게 찍은 SEM 이미지, 설계 데이터', '패턴마다의 레지스트레이션 오차'],
      note: '그림은 이미지 ' + NUM.images + '장으로 줄여 그린 예이며, 오차는 보이도록 실제보다 훨씬 크게 그렸습니다.',
      dir: 'intro', ph: 'tower', emph: 'all', view: 'all', place: null,
      beats: [
        { t: '포토마스크에는 웨이퍼로 옮겨질 회로 패턴이 새겨져 있습니다. 이 예의 패턴은 일정한 간격으로 늘어선 작은 구멍, **컨택홀**(contact hole)입니다.',
          at: 'maskE', view: 'maskTop', ph: 'plain', emph: 'mask' },
        { t: '패턴은 설계 데이터가 정한 위치에 있어야 하지만, 실제로 만들어진 패턴은 그 위치에서 조금 벗어납니다. ==벗어난 방향과 거리가 **레지스트레이션 오차**==(registration error)입니다.',
          at: 'maskBe', view: 'maskB', ph: 'offset', emph: 'mask', look: [['설계 위치', 'desOutB', 'n'], ['실제로 만들어진 컨택홀', 'maskB', 's']] },
        { t: '이 오차는 nm 단위여서 전자현미경(**SEM**)으로 측정합니다. SEM 이미지 한 장에 담기는 영역은 폭이 수 µm뿐이므로, ==측정 영역을 여러 장으로 나눠 찍어야 합니다==.',
          at: 'maskE', view: 'maskTop', dir: 'acquire', ph: 'all', emph: 'mask', pic: 'scaleGap' },
        { t: '나눠 찍은 이미지에서 오차를 구하려면 두 가지 일을 해야 합니다. 이미지들을 ==하나의 좌표로 이어 붙이는 일==과, 설계와 비교하면서 측정 과정에서 더해진 오차를 덜어 내는 일입니다.',
          at: 'towerE', ph: 'halves', data: 'halves' },
        { t: '3D 모델은 이 과정을 아래에서 위로 쌓은 것입니다. 여덟 층 모두 마스크의 같은 영역이며, 층마다 그 단계까지 처리한 결과가 놓여 있습니다.',
          at: 'towerE', data: 'levels' },
        { t: '층 하나가 **단계** 하나입니다. 단계는 해야 하는 일이고, 그 일을 하는 **방법**은 여러 가지일 수 있습니다. 본문은 MaskReg가 기본으로 쓰는 방법으로 설명하고, ==다른 방법은 ‘더 깊이 보기’==에 둡니다.',
          at: 'towerE', data: 'methods' },
        { t: '설명은 컨택홀 A와 B를 따라 진행합니다. ==A는 두 이미지가 겹치는 자리에 있어 두 번 찍히고==, B는 앞에서 확대해 본, 설계 위치에서 크게 벗어난 컨택홀입니다.',
          at: 'towerE', ph: 'lanes', emph: 'flowA', data: 'lanes' }
      ],
      terms: [
        ['레지스트레이션 오차', '패턴의 실제 위치가 설계 위치에서 벗어난 양. 측정한 위치와 설계 위치의 차이(SEM − 설계)에서 측정 오차를 뺀 뒤 남는 값입니다.'],
        ['컨택홀', '마스크 위의 작은 구멍 모양 패턴. 가장 자주 측정하는 패턴이며, 다른 모양은 윤곽선으로 다룹니다.'],
        ['단계와 방법', '단계는 과정에서 해야 하는 일(예: 스티칭, 좌표 보정)이고, 방법은 그 일을 하는 구체적인 알고리즘(예: 이동 창 아핀, RANSAC 아핀)입니다.']
      ],
      more: [
        '프로그램은 두 가지입니다. MaskReg는 사용자에게 배포하는 프로그램이고, 연구용 앱과 노트북은 방법을 비교하는 데 씁니다. 두 프로그램의 단계는 같고, 일부 단계의 방법이 다릅니다. 가장 큰 차이는 좌표 보정으로, MaskReg는 이동 창 아핀을, 연구용 앱은 스트라이프별 드리프트 보정과 RANSAC 전역 아핀을 씁니다.',
        '오차의 부호는 SEM − 설계입니다. 사양서는 이 부호를 잠정적인 것으로 적어 두었습니다(§13의 8번).',
        '설명의 기준은 사양서(docs/SPEC.md)입니다. 동작이 바뀐 이유는 결정 기록(docs/DECISIONS.md)에, 아직 실제 데이터로 확인하지 못한 기능과 알려진 문제는 docs/OPEN.md에 있습니다.'
      ],
      src: ['spec', 'decisions', 'open'] },

    // ---------- 이미지에서 좌표로 ----------
    { id: 'acquire', short: '나눠 찍기', group: G[1], name: '측정 영역을 겹치게 나눠 찍습니다',
      brief: 'SEM은 스테이지로 마스크를 옮겨 가며 측정 영역을 한 장씩 찍습니다. 이웃한 이미지를 조금씩 겹쳐 두는 것이 뒤에 나올 스티칭의 전제입니다.',
      io: ['마스크의 측정 영역', 'SEM 이미지, 이미지마다의 위치 기록과 설계 조각'],
      note: '이미지 ' + NUM.images + '장(스트라이프 3개 × 4장)으로 줄여 그렸습니다. 기록된 위치와 실제 위치의 차이는 보이도록 크게 그렸습니다.',
      dir: 'acquire', ph: 'scan', emph: 'mask', view: 'mask', place: 'mask',
      beats: [
        { t: '**스테이지**가 마스크를 옮기고 SEM이 한 자리씩 찍습니다. 이웃한 이미지는 가장자리가 조금씩 겹치도록 찍는데, ==겹친 부분에 두 번 찍힌 패턴==이 나중에 이미지를 잇는 단서가 됩니다.',
          at: 'maskNE', ph: 'scan' },
        { t: '촬영은 세로로 긴 **스트라이프**(stripe) 단위로 진행합니다. 한 스트라이프를 끝까지 찍은 뒤 옆 스트라이프를 반대 방향으로 찍으므로, ==이웃한 스트라이프는 찍은 시각이 크게 다릅니다==.',
          at: 'maskE', view: 'maskTop', ph: 'order', data: 'order' },
        { t: '이미지마다 찍은 위치가 기록됩니다. 그러나 스테이지가 실제로 멈춘 위치는 기록과 조금 다르므로, ==기록된 위치는 nm 단위까지 믿을 수 없습니다==.',
          at: 'fpAct', view: 'maskTop', ph: 'recorded', look: [['기록된 위치', 'fpRec', 'n'], ['실제로 찍힌 위치', 'fpAct', 's']] },
        { t: '이미지 한 장에는 세 가지가 함께 주어집니다. 이미지 파일, 찍은 위치와 시야가 적힌 메타데이터, 그 자리의 설계를 잘라 낸 OASIS 파일입니다.',
          at: 'maskE', view: 'maskTop', ph: 'one', pic: 'files' }
      ],
      terms: [
        ['SEM', '주사전자현미경. 전자빔으로 표면을 훑어 이미지를 만들며, nm 크기의 패턴을 볼 수 있습니다.'],
        ['스테이지', '마스크를 올려놓고 옮기는 장치. 이미지를 찍을 때마다 그 위치가 기록됩니다.'],
        ['스트라이프', '한 방향으로 이어서 찍은 이미지 한 줄. 이 예에서는 세로 방향입니다.']
      ],
      more: [
        '데이터 폴더에는 이미지(*.jpg), 메타데이터 CSV, ContourCAD 폴더의 OASIS 파일(*.oas)이 들어 있습니다. 파일 이름 끝의 번호가 같은 이미지와 OASIS 파일이 한 쌍입니다. 이미지 이름은 CD와 번호로 끝나고, 설계 파일 이름은 SA로 시작해 같은 번호로 끝납니다.',
        '픽셀 크기는 메타데이터의 시야(FOV)를 이미지의 가로 픽셀 수로 나눠 구합니다. 시야가 2.88 µm이고 2048 × 2048픽셀이면 픽셀 하나가 약 1.4 nm이고, 같은 시야의 1024픽셀 이미지는 약 2.8 nm입니다.',
        '같은 자리를 두 번 찍은 기록이 있으면 나중에 찍은 이미지를 씁니다. 이미지 중심이 1 nm보다 가까운 기록이 남아 있으면 이미지를 읽기 전에 실행을 멈춥니다.',
        '이미지 대신 이미 분석된 윤곽선 CSV가 들어 있는 폴더도 읽을 수 있습니다. 이 경우 컨택홀마다 설계 중심과 SEM 중심이 한 줄에 함께 있어서, 설계와 매칭하는 과정이 필요 없습니다.',
        'SEM 이미지는 8비트 흑백 JPEG입니다. JPEG은 손실 압축이므로 픽셀보다 작은 단위의 위치에 작은 치우침을 만들 수 있습니다.'
      ],
      src: ['spec'] },

    { id: 'detect', short: '윤곽선과 중심', group: G[1], name: '이미지마다 컨택홀의 윤곽선을 구하고 그 중심을 좌표로 삼습니다',
      brief: '위치를 비교하려면 이미지 속의 패턴을 좌표로 바꿔야 합니다. 패턴의 영역을 골라내고, 그 경계를 픽셀보다 잘게 다듬어 윤곽선을 구한 뒤, 윤곽선의 중심을 좌표로 삼습니다. 이 계산은 이미지마다 따로 합니다.',
      io: ['SEM 이미지 한 장', '컨택홀마다의 윤곽선과 중심 좌표 (픽셀 단위)'],
      methods: [['영역 고르기', '밝은 띠가 둘러싼 영역(기본) · 어두운 영역(Otsu) · 3단계 Otsu'], ['경계 다듬기', '중간 밝기(기본) · 임계값 · 가장 큰 기울기 · 다듬지 않음']],
      note: '컨택홀의 모양과 밝기, 잡음은 설명을 위해 그린 것입니다. 이미지 한 장을 256 × 256픽셀로 그렸으므로 픽셀이 실제보다 큽니다.',
      dir: 'detect', ph: 'raw', emph: 'tiles', view: 'tile', place: 'tiles',
      beats: [
        { t: '이 예의 SEM 이미지에서 컨택홀은 안쪽이 어둡고, 가장자리는 **밝은 띠**로 보입니다. 위치를 비교하려면 이 밝기 무늬에서 ==컨택홀마다 좌표 하나==를 얻어야 합니다.',
          at: 't6E', ph: 'raw', look: [['이미지 6', 't6N', 'n']] },
        { t: '먼저 컨택홀에 해당하는 픽셀 영역을 골라냅니다. 기본 방법은 밝은 띠를 찾는 것으로, ==띠가 둘러싼 안쪽 영역 하나를 컨택홀 하나==로 봅니다.',
          at: 't6E', ph: 'band', pic: 'bandHist', deep: 'regions',
          look: [['① 밝은 띠를 찾음', 'h6band', 'e', '', 0.5, 2.2], ['② 띠가 둘러싼 영역 = 컨택홀', 'h6band', 'e', '', 2.2]] },
        { t: '이미지 가장자리에 걸린 컨택홀은 제외합니다. ==일부만 찍힌 모양으로는 중심을 구할 수 없기== 때문입니다.',
          at: 't6E', ph: 'drop', look: [['가장자리에 걸린 컨택홀 (빨간 고리): 제외', 'cut6', 's']] },
        { t: '컨택홀 A를 확대하면, 골라낸 영역의 경계는 픽셀을 따라 계단 모양입니다. 재려는 오차는 픽셀 하나보다 작을 수 있으므로 ==경계를 픽셀보다 잘게== 다시 정해야 합니다.',
          at: 'zoomC', view: 'contact', ph: 'stair', look: [['픽셀을 따라 골라낸 경계', 'zoomN', 'n']] },
        { t: '경계의 점마다 경계를 가로지르는 방향으로 밝기를 읽습니다. 밝기가 구멍 안쪽의 낮은 값에서 밝은 띠의 높은 값으로 올라가는 도중, ==중간 밝기가 되는 지점==을 새 경계로 정합니다.',
          at: 'zoomC', view: 'contact', ph: 'edge', pic: 'edgeProfile', deep: 'edge',
          look: [['① 경계를 가로지르는 방향', 'zoomN', 'n', '', 0.4, 2.2], ['② 이 선을 따라 밝기를 읽음', 'zoomN', 'n', '', 2.2, 4.5], ['③ 중간 밝기인 지점 = 새 경계', 'zoomN', 'n', '', 4.5]] },
        { t: '이렇게 다듬은 경계가 **윤곽선**(contour)이고, 윤곽선이 둘러싼 영역의 무게중심이 컨택홀의 중심입니다. 윤곽선의 모든 점이 함께 정하는 값이어서, 중심은 ==픽셀 단위로 끊기지 않고 그보다 잘게== 정해집니다.',
          at: 'zoomC', view: 'contact', ph: 'centre', deep: 'contours', look: [['윤곽선', 'zoomN', 'n']] },
        { t: '모든 이미지에 같은 계산을 합니다. 결과는 이미지마다의 중심 좌표 목록이며, 아직은 ==그 이미지 안에서만 통하는 픽셀 좌표==입니다.',
          at: 'tilesE', view: 'tiles', ph: 'centres' }
      ],
      terms: [
        ['밝은 띠', 'SEM 이미지에서 패턴의 가장자리가 밝게 보이는 부분.'],
        ['윤곽선', '패턴의 경계를 따라 이은 점들(contour).']
      ],
      more: [
        '순서는 영역 고르기 → 가장자리에 닿았거나 너무 작은 영역(기본 20픽셀 미만) 제외 → 경계 다듬기 → 윤곽선의 무게중심입니다. 영역을 고르기 전에 이미지를 가우시안으로 조금 흐리게 합니다(기본 1.5픽셀).',
        '밝은 띠 방식(band)은 구멍 안이 배경보다 어둡지 않아도 됩니다. 띠 사이에 낀 배경 조각은 볼록한 정도(solidity)가 낮은 것으로 걸러 냅니다(기본 0.9 미만 제외).',
        '경계의 위치는 경계 다듬기가 정합니다. 영역을 고르는 방법은 어떤 컨택홀이 찾아지고 잘못된 영역이 얼마나 섞이는지에 주로 영향을 줍니다.',
        '픽셀 좌표는 왼쪽 위 픽셀의 중심이 원점이고, y가 아래쪽으로 커집니다.'
      ],
      src: ['spec', 'otsu'] },

    // ---------- 이미지 잇기 ----------
    { id: 'overlap', short: '겹침 영역', group: G[2], name: '이미지를 기록된 위치에 놓으면 겹친 곳에서 어긋남이 드러납니다',
      brief: '이미지마다 따로 구한 좌표를 하나의 마스크 좌표로 옮깁니다. 이웃한 이미지가 겹치는 영역에 두 번 찍힌 컨택홀이, 이미지끼리의 위치가 얼마나 틀렸는지 알려 줍니다.',
      io: ['이미지마다의 픽셀 좌표, 기록된 위치', '마스크 좌표(nm)에 놓인 컨택홀, 겹침 영역의 쌍'],
      note: '이미지 위치의 오차와 겹침 영역의 어긋남은 보이도록 크게 그렸습니다.',
      dir: 'overlap', ph: 'ties', emph: 'nominal', view: 'nominal', place: 'nominal',
      beats: [
        { t: '픽셀 좌표에 픽셀 크기를 곱해 nm로 바꾸고, 이미지마다 기록된 위치를 더합니다. 그러면 모든 컨택홀이 ==하나의 마스크 좌표== 위에 놓입니다.',
          at: 'nomE', ph: 'drop', view: 'place', pic: 'frames' },
        { t: '이웃한 이미지가 서로 겹치는 좁은 영역이 **겹침 영역**입니다. 이 안의 컨택홀은 양쪽 이미지에 한 번씩, ==모두 두 번 찍혔습니다==.',
          at: 'nomE', ph: 'strips' },
        { t: '컨택홀 A도 이미지 6과 이미지 11에 모두 찍혔습니다. 같은 컨택홀이므로 한자리에 겹쳐야 하지만, ==두 이미지가 본 A는 서로 떨어져 있습니다==.',
          at: 'pairA2', ph: 'gap', view: 'ovZoom', look: [['이미지 6이 본 A', 'obsA6', 'n', 'is-gold'], ['이미지 11이 본 A', 'obsA11', 's', 'is-gold']] },
        { t: '같은 겹침 영역의 다른 컨택홀들도 같은 방향으로 같은 만큼 벌어져 있습니다. 컨택홀이 아니라 ==이미지를 놓은 위치가 틀린 것==이며, 벌어진 만큼이 두 이미지의 상대 위치 오차입니다.',
          at: 'ovE', ph: 'gapAll', view: 'ovStrip', look: [['이미지 6과 11의 겹침 영역', 'ovN', 'n']] },
        { t: '겹침 영역마다, 같은 컨택홀을 본 두 점을 **쌍**으로 찾아 선으로 이었습니다. 두 이미지의 점이 ==서로에게 가장 가까울 때만== 같은 컨택홀로 봅니다.',
          at: 'nomE', ph: 'ties' }
      ],
      terms: [
        ['겹침 영역', '이웃한 두 이미지에 함께 찍힌 좁은 영역.'],
        ['쌍', '같은 컨택홀을 가리키는 두 점. 겹침 영역에서는 두 이미지가 본 같은 컨택홀이고, 설계와 비교할 때는 SEM에서 잰 위치와 그 설계 위치입니다. 쌍을 찾는 일이 매칭입니다.']
      ],
      more: [
        '좌표 변환은 x = (x픽셀 − 이미지 중심) × 픽셀 크기, y = −(y픽셀 − 이미지 중심) × 픽셀 크기입니다. 픽셀 좌표는 y가 아래로, 마스크 좌표는 y가 위로 커지므로 y의 부호를 뒤집습니다. 이미지와 설계의 방향은 같아서(뒤집힘이나 회전 없음), 이렇게 구한 좌표가 곧 그 이미지의 OASIS 파일 좌표입니다.',
        '쌍을 찾는 거리에는 상한이 있습니다. 기본값은 MaskReg 100 nm, 연구용 앱 25 nm(max_match_nm)입니다.',
        '겹침 영역은 좁아서 컨택홀이 몇 개밖에 들어가지 않습니다. 가장자리에 걸린 컨택홀을 빼면 한 줄만 남기도 합니다.',
        '잘못된 쌍은 지우지 않고 스티칭 뒤의 잔차로 표시합니다. 쌍이 너무 적어서 무작위 표본으로 가려내는 방법(RANSAC)은 이 단계에 쓰지 않습니다.'
      ],
      src: ['spec'] },

    { id: 'stitch', short: '스티칭', group: G[2], name: '겹침 영역의 쌍이 포개지도록 이미지를 옮깁니다',
      brief: '이웃한 이미지끼리 벌어진 만큼을 모든 겹침 영역에서 모아, 이미지마다 얼마나 옮겨야 하는지 구합니다. 이 단계가 스티칭이며, 겹침 영역을 어떻게 쓰느냐에 따라 방법이 나뉩니다.',
      io: ['겹침 영역의 쌍', '이미지마다의 이동량, 하나로 이어진 SEM 좌표'],
      methods: [['겹침을 쓰는 방법', '모든 겹침을 한꺼번에(기본) · 찍은 순서 먼저 · 한 장씩 놓기 · 잔차로 고르기'], ['이미지마다 구하는 값', '평행 이동']],
      note: '이미지를 옮긴 양과 이동량 화살표는 보이도록 크게 그렸습니다.',
      dir: 'stitch', ph: 'joined', emph: 'stitched', view: 'stitched', place: 'stitched',
      beats: [
        { t: '파노라마 사진은 겹친 부분의 같은 물체가 포개지도록 사진을 밀어 맞춰서 만듭니다. **스티칭**(stitching)도 같은 방식으로, ==겹침 영역의 쌍이 포개지도록== 이미지를 옮깁니다.',
          at: 'stE', ph: 'before' },
        { t: '이미지 6을 오른쪽 이웃에 맞추면 아래쪽 이웃과 더 어긋나고, 아래쪽에 맞추면 오른쪽과 어긋납니다. 이웃이 여럿이어서 ==한 쌍씩 차례로 맞출 수는 없습니다==.',
          at: 'st6E', ph: 'tug', view: 'stTug',
          look: [['이미지 6', 'st6', 'n'], ['오른쪽 이웃에 맞추면 아래쪽 겹침이 벌어짐', 'st6S', 's', '', 0.5, 2.5], ['아래쪽 이웃에 맞추면 오른쪽 겹침이 벌어짐', 'st6NE', 'n', '', 2.5]] },
        { t: '기본 방법은 모든 겹침 영역을 한꺼번에 씁니다. ==모든 쌍이 벌어진 거리를 통틀어 가장 작게 만드는 이동량==을 이미지마다 계산합니다(**최소제곱법**). 화살표가 그 이동량입니다.',
          at: 'stE', ph: 'solve', pic: 'springs', deep: 'ways' },
        { t: '벌어져 있던 쌍들이 거의 포개졌습니다. 중심마다 측정 잡음이 있어서 ==모든 쌍을 동시에 완전히 겹치게 하는 이동량은 없으며==, 남은 어긋남은 스티칭이 잘 됐는지 판단하는 데 씁니다.',
          at: 'pairA3', ph: 'joined', view: 'stZoom', look: [['두 이미지가 본 A', 'pairA3', 'e', 'is-gold']] },
        { t: '겹침 영역은 이미지끼리의 상대 위치만 알려 줍니다. 모든 이미지를 똑같이 밀어도 겹침은 그대로이므로, ==전체가 통째로 밀린 양은 스티칭으로 정할 수 없습니다==. 이 양은 뒤의 좌표 보정에서 설계와 맞출 때 함께 빠집니다.',
          at: 'stE', ph: 'gauge', deep: 'models' },
        { t: '이제 모든 컨택홀이 이음매 없는 하나의 좌표에 놓였습니다. 이 좌표가 설계와 얼마나 다른지는 아직 모릅니다.',
          at: 'stE', ph: 'done', deep: 'intrafield' }
      ],
      terms: [
        ['스티칭', '여러 이미지를 겹친 부분을 근거로 하나의 좌표에 이어 붙이는 일.'],
        ['최소제곱법', '조건이 미지수보다 많아 모두 만족시킬 수 없을 때, 어긋남의 제곱을 더한 값이 가장 작아지는 답을 고르는 방법.']
      ],
      more: [
        '겹침 영역마다 먼저 두 이미지의 상대 이동을 구합니다. 쌍들의 차이의 중앙값에서 시작해, 다른 쌍들과 동떨어진 쌍을 빼고 다시 구하기를 몇 번 반복합니다.',
        '그다음 모든 겹침 영역의 상대 이동을 쌍의 수로 가중해 한 번에 풉니다. 서로 이어진 가장 큰 이미지 묶음만 풀고, 이어지지 않은 이미지는 ‘스티칭되지 않음’으로 따로 보고합니다.',
        'MaskReg의 Stitching 탭은 이미지의 테두리, 사용한 겹침, 쌍을 찾지 못한 겹침, 스티칭되지 않은 이미지를 구분해 보여 줍니다.'
      ],
      src: ['spec'] },

    // ---------- 설계와 비교 ----------
    { id: 'design', short: '설계 위치', group: G[3], name: '설계 데이터에서 컨택홀이 있어야 할 위치를 읽습니다',
      brief: '측정한 위치를 판단할 기준은 설계 데이터입니다. 이미지마다 딸린 OASIS 파일에서 컨택홀의 설계 위치를 구해 마스크 좌표에 놓습니다.',
      io: ['이미지마다의 OASIS 파일', '컨택홀의 설계 위치'],
      note: '조각의 모양과 개수, 톤이 반전된 파일의 위치는 설명을 위해 정한 것입니다.',
      dir: 'design', ph: 'squares', emph: 'design', view: 'design', place: 'design',
      beats: [
        { t: '이미지마다 그 자리의 설계를 잘라 낸 OASIS 파일이 하나씩 있습니다. 점선 하나가 파일 하나의 범위이고, 파란 도형이 컨택홀의 설계 모양입니다.',
          at: 'desE', ph: 'squares' },
        { t: '파일 안에서 컨택홀 하나는 여러 조각의 도형으로 나뉘어 저장되어 있습니다. 조각을 하나로 합친 모양의 무게중심을 ==그 컨택홀의 설계 위치==로 씁니다. SEM 이미지에서 윤곽선의 무게중심을 쓴 것과 같은 기준입니다.',
          at: 'desA', view: 'desZoom', ph: 'fracture',
          look: [['파일에 저장된 조각', 'desA', 'e', '', 0, 2.2], ['합친 모양의 무게중심 = 설계 위치', 'desA', 'e', '', 2.2]] },
        { t: '구멍이 아니라 구멍의 바깥쪽을 도형으로 그려 둔 파일도 있습니다(**톤 반전**). 파일만으로는 구별할 수 없어서, 두 방식으로 읽어 본 뒤 SEM에서 찾은 컨택홀과 맞는 쪽을 택합니다.',
          at: 'desE', ph: 'tone', pic: 'tone', look: [['톤이 반전된 파일', 'revT', 'n']] }
      ],
      terms: [
        ['OASIS', '반도체 설계 도형을 담는 파일 형식(.oas).'],
        ['톤 반전', '패턴 자체가 아니라 패턴을 뺀 나머지 영역을 도형으로 그린 설계.']
      ],
      more: [
        'OASIS 파일은 KLayout의 Python 모듈로 읽습니다. 셀 계층을 펼치고, 같은 레이어의 도형을 모두 합친 뒤(불 연산 OR), 합친 모양마다 넓이의 무게중심과 가로·세로 크기를 구합니다.',
        '파일 좌표의 원점은 이미지 중심입니다. 메타데이터의 위치를 더하면 마스크 좌표가 됩니다. 파일 테두리에 닿은 설계 컨택홀은 SEM 쪽에서 가장자리의 컨택홀을 뺀 것과 같은 이유로 제외합니다.',
        '이웃한 파일의 설계는 겹침 영역에서 정확히 일치하지 않을 수 있습니다. 그래서 설계 쪽 파일도 SEM 이미지와 같은 방법으로 평행 이동만 구해 이어 붙이고, 그 좌표를 비교의 기준으로 씁니다.',
        '톤은 이미지마다 판정합니다. 정상 톤으로 읽었을 때 SEM 컨택홀의 50% 이상이 설계와 매칭되면 정상 톤, 그렇지 않고 반전 톤으로 읽었을 때 50% 이상이면 반전 톤으로 봅니다. 둘 다 아니면 그 이미지는 측정에서 빼고 표시해 둡니다.',
        '측정 영역 전체를 담은 큰 파일 하나가 아니라 이미지마다 작은 파일을 읽으므로, 처리 시간은 파일 크기보다 파일 수에 좌우됩니다.'
      ],
      src: ['spec', 'klayout'] },

    { id: 'match', short: '설계와 비교', group: G[3], name: '컨택홀마다 측정한 위치와 설계 위치의 차이를 구합니다',
      brief: '이어 붙인 SEM 좌표를 설계 위에 겹쳐 놓고 컨택홀끼리 매칭합니다. 쌍마다 구한 차이에는 패턴의 오차와 측정 오차가 함께 들어 있어서, 아직 결과로 쓸 수 없습니다.',
      io: ['하나로 이어진 SEM 좌표, 설계 위치', '컨택홀마다의 차이 (SEM − 설계)'],
      note: '차이를 나타내는 화살표는 보이도록 크게 그렸습니다.',
      dir: 'match', ph: 'arrows', emph: 'pairs', view: 'pairs', place: 'pairs',
      beats: [
        { t: '이어 붙인 SEM 좌표(초록 점)를 설계 위치(파란 도형) 위에 겹쳐 놓았습니다. SEM에서 찾은 컨택홀을 ==가장 가까운 설계 컨택홀과 매칭==해 쌍을 만듭니다.',
          at: 'parE', ph: 'pair' },
        { t: 'A처럼 두 이미지에 찍힌 컨택홀은 측정값이 둘입니다. 같은 컨택홀의 측정값은 평균해서 하나로 합칩니다.',
          at: 'parA', view: 'parZoom', ph: 'merge', look: [['A의 측정값 둘 → 평균 하나', 'parA', 'e', 'is-gold']] },
        { t: '쌍마다 SEM 위치에서 설계 위치를 뺀 값을 화살표로 그렸습니다. 이 값이 **차이**(SEM − 설계)입니다.',
          at: 'parE', ph: 'arrows', look: [['A', 'parA', 'e', 'is-gold'], ['B', 'parB', 'w', 'is-bad']] },
        { t: '화살표들은 제각각이 아닙니다. 이웃끼리 방향과 길이가 비슷하고 영역을 따라 서서히 바뀝니다. 스테이지와 SEM의 배율·회전 오차, 촬영 중의 드리프트처럼 ==좌표 전체를 함께 움직이는 오차==가 들어 있다는 뜻입니다.',
          at: 'parE', ph: 'flow' },
        { t: '따라서 이 차이는 아직 패턴의 오차가 아닙니다. 차이에서 **측정 오차**를 덜어 내야 레지스트레이션 오차가 남으며, 다음 단계인 좌표 보정이 그 일을 합니다.',
          at: 'parE', ph: 'flow', pic: 'layers' }
      ],
      terms: [
        ['차이 (SEM − 설계)', '측정한 위치에서 설계 위치를 뺀 값. 이 투어에서 ‘차이’는 이 값을 뜻합니다.'],
        ['측정 오차', '패턴이 아니라 측정 과정(스테이지, SEM, 시간에 따른 변화)에서 생긴 오차.']
      ],
      more: [
        '이미지 한 장이 설계에서 통째로 밀려 있을 수 있습니다. 그래서 매칭하기 전에 이미지마다 공통 이동량을 먼저 찾습니다. SEM 컨택홀과 설계 컨택홀의 가능한 조합에서 나온 차이를 모아 가장 많이 나타나는 이동량을 고르고, 그만큼 옮긴 상태에서 서로 가장 가까운 것끼리 매칭합니다. 이 이동량은 쌍을 고르는 데만 쓰고 차이를 계산할 때는 쓰지 않습니다.',
        'MaskReg는 스티칭한 위치에서 이미지를 한 장씩 매칭합니다. 이미 매칭한 이웃 이미지가 있으면 그 이웃들의 차이를 출발점으로 삼습니다.',
        '여러 이미지에 찍힌 컨택홀을 합칠 때는 설계 위치가 5 nm 안에 있는 측정값을 같은 컨택홀로 봅니다. SEM 위치는 기준으로 쓰지 않습니다. 재려는 오차가 들어 있는 값이기 때문입니다.'
      ],
      src: ['spec'] },

    // ---------- 좌표 보정 ----------
    { id: 'calib', short: '좌표 보정', group: G[4], name: '차이에서 측정 오차를 추정해 빼는 단계가 좌표 보정입니다',
      brief: '차이(SEM − 설계)에는 패턴의 오차와 측정 오차가 섞여 있습니다. 측정 오차는 위치에 따라 서서히 변한다고 보고 차이에서 추정해 빼며, 추정하는 방법은 프로그램마다 다릅니다.',
      io: ['컨택홀마다의 차이 (SEM − 설계)', '측정 오차를 뺀 차이'],
      methods: [['MaskReg', '이동 창 아핀 (창 하나를 모든 스트라이프에 걸쳐, 또는 스트라이프마다 따로)'], ['연구용 앱', '스트라이프별 드리프트 보정 뒤 RANSAC 전역 아핀']],
      note: '점이 설계 위치에서 벗어난 거리는 보이도록 크게 그렸습니다. 창의 높이와 이동 간격은 이미지 12장짜리 그림에 맞게 줄였습니다.',
      dir: 'calib', ph: 'done', emph: 'calib', view: 'calib', place: 'calib',
      beats: [
        { t: '초록 점은 SEM에서 잰 위치, 파란 점은 설계 위치이고, 둘을 잇는 선이 차이입니다. 이웃한 컨택홀은 차이의 방향과 길이가 거의 같습니다. ==이웃이 함께 겪는 어긋남은 측정에서 온 것==으로 봅니다.',
          at: 'caE', ph: 'raw' },
        { t: '**좌표 보정**(calibration)은 이 생각에서 출발합니다. 측정 오차는 위치에 따라 서서히 변하고 패턴의 오차는 컨택홀마다 제각각이라고 보고, 차이에서 ==서서히 변하는 부분만 추정해 뺍니다==. 남는 것이 패턴의 오차입니다.',
          at: 'caE', ph: 'idea', pic: 'separate', look: [['세로로 이웃한 컨택홀을 이은 선: 이웃이 함께 겪는 어긋남', 'rule2', 'e']] },
        { t: '서서히 변하는 부분의 첫째는 좌표 전체의 틀어짐입니다. SEM의 배율이나 방향이 조금 틀리면, 투명 필름에 찍은 좌표가 설계 위에서 통째로 밀리고, 늘어나고, 돌아간 것처럼 됩니다. 이 틀어짐을 하나로 묶은 것이 **아핀 변환**(affine transform)입니다.',
          at: 'caE', ph: 'film', pic: 'affineTerms' },
        { t: '둘째는 **드리프트**(drift)입니다. 측정하는 동안 SEM이 보는 위치가 조금씩 흘러가서, 설계에서는 일직선인 컨택홀의 열(세로로 늘어선 줄)이 측정한 좌표에서는 휘어 있습니다. 아핀 변환은 ==직선을 직선으로만 옮기므로 휜 것은 펴지 못합니다==.',
          at: 'rule2', ph: 'bend', look: [['곧은 자', 'rule0', 'w'], ['휘어 있는 열', 'rule2', 'e']] },
        { t: '스트라이프 안에서는 한 방향으로 차례로 찍으므로 y 위치가 곧 찍은 순서입니다. 그래서 드리프트는 y를 따라 나타나고, ==스트라이프마다 찍은 시각이 달라 휜 모양도 다릅니다==.',
          at: 'caE', ph: 'stripes', data: 'order6' },
        { t: 'MaskReg의 좌표 보정 방법은 **이동 창 아핀**입니다. y 방향으로 좁은 창 안에서는 휜 열도 거의 직선이므로, ==창마다 아핀 변환을 따로 맞춰 뺀 뒤 창을 조금씩 위로 옮깁니다==. 좌표 전체의 틀어짐과 드리프트가 함께 빠집니다.',
          at: 'caE', ph: 'sweepAll', pic: 'bendChords', deep: 'window',
          look: [['창: 이 안의 컨택홀로 아핀 변환을 맞춤', 'winN', 'n'], ['맞춘 변환을 가운데 구간에 적용', 'midW', 'w', 'is-v']] },
        { t: '창 하나에는 세 스트라이프의 컨택홀이 함께 들어갑니다. 스트라이프마다 드리프트가 다르면 아핀 변환 하나로 모두 맞출 수 없어서, 보정한 뒤에도 ==스트라이프마다 다른 차이가 남습니다==.',
          at: 'caE', ph: 'leftAll', pic: 'stripeFit', pb: 0,
          look: [['스트라이프 1', 'st6S0', 'n', 'is-f0'], ['2', 'st6S1', 'n', 'is-f1'], ['3', 'st6S2', 'n', 'is-f2'],
            ['점의 색: 남은 차이의 방향 (파랑 ← · 빨강 →)', 'caS', 's']] },
        { t: '그래서 ==창을 스트라이프마다 따로 움직이도록 설정할 수 있습니다==. 창이 자기 스트라이프의 드리프트만 따라가므로, 스트라이프마다 달랐던 차이도 함께 줄어듭니다.',
          at: 'caE', ph: 'sweepStripes', pic: 'stripeFit', pb: 1,
          look: [['스트라이프 1의 창', 'winN', 'n', 'is-f0'], ['2의 창', 'win1N', 'n', 'is-f1'], ['3의 창', 'win2N', 'n', 'is-f2'],
            ['점의 색: 남은 차이의 방향 (파랑 ← · 빨강 →)', 'caS', 's']] },
        { t: '보정은 좌표 전체에 걸친 흐름과 휨을 빼고, ==컨택홀마다 제각각인 차이==를 남깁니다. B처럼 크게 벗어나게 만들어진 컨택홀은 그대로 드러납니다.',
          at: 'caE', ph: 'done', look: [['B', 'caB', 'e', 'is-bad']] },
        { t: '여기까지가 MaskReg의 방법입니다. 방법을 비교하는 데 쓰는 연구용 앱은 같은 단계를 두 번에 나눠서 합니다. 먼저 ==스트라이프마다 드리프트를 곡선으로 구해 뺍니다==.',
          at: 'fenceS2', ph: 'altDrift', view: 'calibSide', deep: 'drift',
          look: [['스트라이프 1', 'fenceW0', 'n', 'is-f0'], ['스트라이프 2', 'fenceW1', 'n', 'is-f1'], ['스트라이프 3', 'fenceW2', 'n', 'is-f2'],
            ['세워 그린 그래프: y를 따라 본 차이의 평균', 'fenceS1', 'n', '', 0.6, 3.0], ['휜 부분이 드리프트: 빼면 직선으로 펴짐', 'fenceS1', 'n', '', 3.0]] },
        { t: '그다음 좌표 전체에 아핀 변환 하나를 맞춥니다. 크게 벗어난 컨택홀이 변환을 끌어당기지 않도록, 컨택홀 셋으로 변환을 만들어 보고 ==가장 많은 컨택홀이 들어맞는 변환==을 고르는 **RANSAC**을 씁니다.',
          at: 'caE', ph: 'altRansac', data: 'iter', deep: 'ransac' },
        { t: '어느 방법이든 한계는 같습니다. 패턴의 실제 오차도 위치에 따라 서서히 변한다면 측정 오차와 구별되지 않아 ==함께 빠집니다==. 마스크 전체가 고르게 늘어나거나 돌아간 오차가 그 예입니다.',
          at: 'caE', ph: 'limit', pic: 'limits' }
      ],
      terms: [
        ['좌표 보정', '차이에서 측정 오차를 추정해 빼는 단계(calibration). 추정하는 방법으로 이동 창 아핀과 RANSAC 전역 아핀이 있습니다.'],
        ['아핀 변환', '평행 이동, 배율, 회전, 기울어짐(직교도)을 합친 좌표 변환. 직선은 직선으로, 평행선은 평행선으로 옮깁니다.'],
        ['드리프트', '측정하는 동안 장비가 보는 위치가 시간에 따라 조금씩 변하는 현상.'],
        ['이동 창 아핀', 'y를 따라 움직이는 창마다 따로 맞춘 아핀 변환(moving-window affine). MaskReg가 쓰는 좌표 보정 방법입니다.'],
        ['RANSAC', '무작위로 고른 최소한의 표본으로 변환을 만들고, 가장 많은 데이터가 들어맞는 변환을 고르는 방법(random sample consensus).']
      ],
      more: [
        'MaskReg는 이동 창 아핀만 수행하며, 드리프트 보정과 RANSAC은 하지 않습니다. 창의 높이와 이동 간격의 기본값은 40 µm와 5 µm입니다(moving_window_um, moving_step_um).',
        '기본 설정에서는 창 하나가 모든 스트라이프에 걸칩니다. moving_window_per_stripe를 켜면 스트라이프마다 따로 맞춥니다.',
        '연구용 앱은 드리프트 보정을 아핀 변환보다 먼저 합니다. 보정 전의 데이터에 맞춘 아핀 변환은 패턴의 실제 오차 일부를 가져갈 수 있기 때문입니다. 전체에 대한 아핀 변환은 마지막의 RANSAC 한 번뿐이며, 허용 범위는 0.5 nm로 고정되어 있습니다.',
        '모든 컨택홀에 공통인 평행 이동은 어느 방법에서나 결과에 영향을 주지 않습니다. 스티칭이 정하지 못한 ‘전체가 통째로 밀린 양’이 여기서 함께 빠집니다.'
      ],
      src: ['spec', 'decisions'] },

    // ---------- 결과 ----------
    { id: 'report', short: '결과', group: G[5], name: '좌표 보정을 거치고 남은 차이가 레지스트레이션 오차입니다',
      brief: '측정 오차를 덜어 내고 남은 값을 컨택홀마다 보고합니다. 화살표 지도, 색 지도, 행·열 평균, 통계는 같은 값을 서로 다른 범위에서 보여 줍니다.',
      io: ['측정 오차를 뺀 차이', '컨택홀마다의 레지스트레이션 오차, 지도와 통계'],
      note: '오차 화살표는 보이도록 크게 그렸습니다. 화살표의 길이와 색은 설명을 위해 만든 예이며 실제 측정 결과가 아닙니다.',
      dir: 'report', ph: 'arrows', emph: 'report', view: 'report', place: 'report',
      beats: [
        { t: '좌표 보정을 거치고 남은 차이가 컨택홀마다의 레지스트레이션 오차입니다. 좌표 전체에 걸쳐 있던 흐름을 빼고 나면 ==패턴마다 제각각인 오차==가 남습니다.',
          at: 'reE', ph: 'arrows' },
        { t: 'A의 화살표는 짧고 B의 화살표는 깁니다. 처음에 마스크에서 확대해 본 대로 B는 설계 위치에서 크게 벗어나 있고, ==그 방향과 거리가 화살표로 드러납니다==.',
          at: 'reA', ph: 'truth', view: 'reAB', look: [['A', 'reA', 'e', 'is-gold'], ['B', 'reB', 'es', 'is-bad']] },
        { t: '오차의 x 성분(dx)을 색으로 나타내면 지도가 됩니다. 어느 영역이 어느 쪽으로 밀렸는지, 유난히 큰 값이 어디에 있는지 한눈에 보입니다. y 성분(dy)도 같은 방식으로 그립니다.',
          at: 'reE', ph: 'heat', look: [['색: 컨택홀마다의 dx (파랑 ← · 빨강 →)', 'reN', 'n']] },
        { t: '지도 옆에는 행마다의 평균을, 아래에는 열마다의 평균을 둡니다. 컨택홀 하나하나의 값에 묻혀 있던 ==위치에 따른 경향==이 평균에서 드러납니다.',
          at: 'rowWall', ph: 'profiles', view: 'reWalls', look: [['행 평균', 'rowWall', 'n'], ['열 평균', 'colWall', 's']] },
        { t: '전체를 요약하는 값은 성분마다의 평균, 3σ, 최댓값입니다. 3σ는 표준편차의 세 배로, 마스크의 위치 정밀도를 나타낼 때 흔히 쓰는 값입니다.',
          at: 'reE', ph: 'heat', pic: 'stats', deep: 'views' },
        { t: '이 값을 읽을 때는 좌표 보정이 무엇을 가져갔는지 함께 봐야 합니다. 서서히 변하는 오차는 보정에서 빠졌으므로, 지도에 남은 것은 ==주변과 다르게 벗어난 만큼==입니다.',
          at: 'reE', ph: 'heat' }
      ],
      terms: [
        ['dx, dy', '오차의 x 성분과 y 성분(nm).'],
        ['3σ', '표준편차의 세 배.']
      ],
      more: [
        '오차는 설계와 매칭된 모든 컨택홀에 대해 계산합니다. 부호는 SEM − 설계입니다.',
        'MaskReg는 결과를 데이터 폴더의 MaskReg_analysis.npz에 저장합니다. 폴더를 다시 열면 새로 계산하지 않고 저장된 결과를 보여 주며, 새로 실행하면 이전 결과는 MaskReg_backups 폴더로 옮겨 둡니다.',
        '다른 장비로 측정한 같은 마스크의 결과(X, Y, dX, dY 네 열의 텍스트 파일)를 불러와 지도와 행 평균에 겹쳐 비교할 수 있습니다.',
        'Map data 메뉴로 측정 위치와 오차(x, y, dx, dy)를 복사하거나 파일로 내보낼 수 있습니다.'
      ],
      src: ['spec'] },

    // ---------- 정리 ----------
    { id: 'recap', short: '전체 흐름', group: G[6], name: '단계마다 차이에서 한 가지씩 덜어 내면 패턴의 오차가 남습니다',
      brief: '과정 전체는 두 부분입니다. 앞부분은 나눠 찍은 이미지를 하나의 좌표로 만들고, 뒷부분은 그 좌표를 설계와 비교해 측정 오차를 덜어 냅니다. 단계는 정해져 있고, 단계마다 쓰는 방법은 데이터에 맞게 고릅니다.',
      io: null,
      note: '3D 모델은 설명을 위해 만든 예를 그린 것입니다.',
      dir: 'recap', ph: 'flow', emph: 'all', view: 'all', place: null,
      beats: [
        { t: 'SEM이 측정 영역을 겹치게 나눠 찍고, 이미지마다 컨택홀의 윤곽선과 중심을 ==픽셀보다 잘게== 구했습니다.',
          at: 'L1n', view: 'recapLow', emph: 'recapLow', ph: 'low' },
        { t: '기록된 위치에 놓은 이미지는 겹침 영역에서 어긋나 있었고, 스티칭이 ==겹침 영역의 쌍이 포개지도록== 이미지를 옮겨 하나의 좌표로 이었습니다.',
          at: 'L3n', view: 'recapMid', emph: 'recapMid', ph: 'mid' },
        { t: '설계 위치와 매칭해 컨택홀마다 차이를 구했습니다. 이 차이에는 ==패턴의 오차와 측정 오차가 함께== 들어 있었습니다.',
          at: 'L5n', view: 'recapHigh', emph: 'recapHigh', ph: 'high' },
        { t: '좌표 보정이 서서히 변하는 측정 오차를 차이에서 추정해 뺐고, ==남은 차이가 레지스트레이션 오차==가 되었습니다.',
          at: 'L7n', view: 'recapTop', emph: 'recapTop', ph: 'top' },
        { t: '단계마다 차이에서 한 가지씩 덜어 냈습니다. 스티칭은 이미지마다의 위치 오차를, 좌표 보정은 좌표 전체의 틀어짐과 드리프트를 덜어 냈습니다. ==단계는 그대로 두고 방법만 데이터에 맞게 바꿉니다==.',
          at: 'towerE', ph: 'lanes', emph: 'flowA', pic: 'peel' }
      ],
      terms: [],
      more: [
        '사양서는 과정을 S1–S8로 나눕니다. 설계 읽기(S1), 패턴 찾기(S2), 기록된 위치에 놓기(S3), 겹침 영역의 쌍 찾기(S4), 스티칭(S5), 설계와 매칭(S6), RANSAC 전역 아핀(S7), 오차 계산과 보고(S8)이며, 이동 창 아핀과 드리프트 보정은 S8에 적혀 있습니다.',
        '투어의 그림은 설명을 위해 만든 예를 계산해 그린 것입니다. 실제 데이터에서의 정확도나 처리 시간을 보여 주지 않습니다.'
      ],
      src: ['spec'] }
  ];
