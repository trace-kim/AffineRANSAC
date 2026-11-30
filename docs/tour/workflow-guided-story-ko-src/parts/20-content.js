  // ---------- content ----------
  // Plain data and pure helpers only: the build evaluates the 2x parts on their own to check them and to
  // write the static text version. In text, **…** marks a term where it is introduced, and ==…== the one
  // phrase of a beat the reader should hold on to (at most one per beat).
  const FONT = "'Pretendard','Apple SD Gothic Neo','Malgun Gothic','맑은 고딕','Noto Sans KR',system-ui,sans-serif";

  // Sources: [label, url]. The repository's own documents are linked relative to this page (docs/tour/).
  const SOURCES = {
    spec: ['AffineRANSAC 사양서(docs/SPEC.md): 좌표계, 입력, 처리 단계 S1–S8, RANSAC, 아핀 모델', '../SPEC.md'],
    decisions: ['AffineRANSAC 결정 기록(docs/DECISIONS.md): 바뀐 동작과 그 이유', '../DECISIONS.md'],
    open: ['AffineRANSAC 남은 일과 알려진 문제(docs/OPEN.md)', '../OPEN.md'],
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

  // Which program runs which step (사양서의 "Release app MaskReg"와 노트북 흐름). Shown in "근거와 한계"
  // and in the static text: [step, research app and notebooks, MaskReg].
  const FLOWS = [
    ['사진을 읽고 컨택 찾기', '예', '예'],
    ['스티칭', '예 (이음 방법 4가지)', '예 (같은 4가지)'],
    ['사진 안의 왜곡 보정', '보정한 결과를 따로 계산해 비교', '선택 (기본은 꺼짐)'],
    ['설계와 짝짓기', '사진을 처음 놓은 위치에서', '스티칭한 위치에서 사진마다'],
    ['드리프트 보정', '예 (전체 또는 줄마다)', '아니요'],
    ['RANSAC 아핀', '예', '아니요'],
    ['이동 창 아핀', '예 (RANSAC과 비교용)', '예 (줄마다, 보고하는 오차)'],
    ['윤곽선 패턴(contours)', '아니요', '스티칭까지만']
  ];

  // The tour. One chapter per level of the 3D model, in the order the data passes them (bottom to top),
  // so that a click on a level opens the chapter about it. The whole tour follows one contact, A, which two
  // images share: from the photomask at the bottom to its registration error at the top.
  //   beat: t   one idea in one or two sentences, shown in a note inside the 3D view beside the part it
  //             describes; at: the anchor the note is placed beside;
  //         side  the side of the subject the note takes ('e', 'n', 'w') instead of the one the layout chooses;
  //         view / dir / ph / emph   camera view, director, phase and emphasis set (default: the chapter's);
  //         look  part names pinned to the model [[text, anchor, side]]; data: a set of live values (DATA);
  //         pic / pb  a close-up drawn in the note where the 3D model cannot show the idea, and its stage;
  //         deep  the deep dive (DEEP) this beat offers.
  //   brief: what the level does, shown in the card through the whole chapter; note: what is illustrative;
  //   terms: [term, definition]; more: details behind 자세히; src: keys of SOURCES; place: the level.
  const G = ['들어가며', '사진에서 좌표로', '사진 잇기', '설계와 비교', '보고', '정리'];
  const CHAPTERS = [
    // ---------- 들어가며 ----------
    { id: 'intro', short: '재려는 것', group: G[0], name: '마스크 패턴이 설계 위치에서 벗어난 양을 잽니다',
      brief: '포토마스크에 실제로 만들어진 패턴은 설계가 정한 위치에서 몇 nm씩 벗어나 있습니다. 이 저장소는 영역을 겹쳐 찍은 SEM 사진들을 이어 붙이고 설계와 비교해, 패턴마다 그 차이를 계산합니다.',
      note: '3D 모델의 패턴 배치와 오차는 설명을 위해 정한 값이며, 오차는 실제보다 훨씬 크게 그렸습니다.',
      dir: 'intro', ph: 'tower', emph: 'all', view: 'all', place: null,
      beats: [
        { t: '포토마스크의 패턴은 설계 파일이 정한 위치에 있어야 합니다. 실제 패턴이 그 위치에서 벗어난 양을 **레지스트레이션 오차**(registration error)라고 합니다.',
          at: 'maskA', view: 'maskA', ph: 'offset', emph: 'mask', look: [['설계 위치', 'desOutA', 'n'], ['실제 패턴', 'maskA', 's']] },
        { t: '이 오차는 패턴 하나에 몇 nm 수준인데, ==SEM 사진 한 장의 시야는 몇 µm==에 불과합니다. 그래서 넓은 영역을 재려면 사진 여러 장을 겹쳐 찍어 이어 붙여야 합니다.',
          at: 'maskE', view: 'mask', dir: 'acquire', ph: 'all', emph: 'mask', pic: 'scaleGap' },
        { t: '화면의 3D 모델은 처리 단계를 ==아래에서 위로 쌓은 것==입니다. 층마다 같은 영역을, 그 단계까지 처리한 결과로 그렸습니다.',
          at: 'towerE', data: 'levels' },
        { t: '투어는 컨택 홀 하나를 따라갑니다. 이 컨택 A는 ==두 사진이 겹친 곳에 있어 두 번 찍혔고==, 맨 위층에서 A의 오차가 나옵니다.',
          at: 'towerE', ph: 'laneA', emph: 'flowA', look: [['컨택 A', 'maskA', 'w'], ['A의 오차', 'reA', 'w']] },
        { t: '처리는 크게 두 가지 일입니다. ==사진들을 하나로 이어 붙이는 일==과, 이어 붙인 좌표를 설계와 비교해 측정 쪽의 오차를 걷어 내는 일입니다.',
          at: 'towerE', ph: 'halves', data: 'halves' }
      ],
      terms: [
        ['레지스트레이션 오차', '패턴의 실제 위치와 설계 위치의 차이. 이 저장소는 측정값 − 설계(SEM − 설계)로 계산합니다.'],
        ['컨택 홀', '마스크 위의 작은 구멍 모양 패턴. 이 저장소가 기본으로 다루는 패턴이며, 다른 모양은 윤곽선으로 다룹니다.']
      ],
      more: [
        '오차의 부호는 SEM − 설계입니다. 사양서는 이 부호를 잠정으로 두고 있으며(§13의 8번), 부호를 정하는 곳은 registration.registration_error() 한 곳뿐입니다.',
        '이 저장소의 프로그램은 둘입니다. 연구용 앱과 노트북은 이 투어의 단계를 모두 거칩니다. 사용자에게 배포하는 MaskReg는 스티칭과 설계 짝짓기까지 같은 길을 가다가, 드리프트 보정과 RANSAC 없이 이동 창 아핀으로 오차를 냅니다(9단계의 ‘더 깊이 보기’). 어느 프로그램이 어느 단계를 하는지는 ‘투어의 근거와 한계’에 표로 정리했습니다.',
        '사양서(docs/SPEC.md)가 코드가 하는 일의 기준입니다. 결정 기록(docs/DECISIONS.md)에는 동작이 바뀐 이유가, docs/OPEN.md에는 아직 실제 데이터로 확인하지 않은 기능과 알려진 문제가 있습니다.'
      ],
      src: ['spec', 'decisions', 'open'] },

    // ---------- 사진에서 좌표로 ----------
    { id: 'acquire', short: '나눠 찍기', group: G[1], name: 'SEM이 측정 영역을 겹치게 나눠 찍습니다',
      brief: '측정 영역은 SEM 사진 여러 장으로 나뉘어 찍힙니다. 사진마다 이미지 파일, 찍은 위치가 적힌 메타데이터, 그 자리의 설계를 잘라 낸 OASIS 파일이 함께 들어옵니다.',
      note: '사진 12장(세로 줄 3개 × 4장)으로 줄여 그렸습니다. 실제 측정에서는 사진이 훨씬 많습니다.',
      dir: 'acquire', ph: 'scan', emph: 'mask', view: 'mask', place: 'mask',
      beats: [
        { t: '스테이지가 마스크를 옮기는 동안 SEM이 한 자리씩 사진을 찍습니다. 이웃한 사진은 ==가장자리가 조금씩 겹치게== 찍습니다.',
          at: 'maskE', ph: 'scan' },
        { t: '사진은 세로 줄(stripe) 단위로 찍습니다. 한 줄을 다 찍으면 옆 줄로 옮겨 방향을 바꿔 찍으므로, ==줄마다 찍은 시간이 크게 다릅니다==.',
          at: 'maskE', ph: 'order', data: 'order' },
        { t: '사진 한 장의 시야가 2.88 µm이고 2048 × 2048 픽셀이면 픽셀 하나는 1.40625 nm입니다. 픽셀 크기는 ==시야를 불러온 사진의 폭으로 나눠== 구하므로, 1024픽셀 사진이면 2.8125 nm가 됩니다.',
          at: 'maskE', ph: 'one', pic: 'pixelSize' },
        { t: '메타데이터에는 사진마다 찍은 위치가 적혀 있습니다. 이 위치는 사진을 ==대략 놓는 출발점==으로만 쓰고, 사진끼리의 정확한 위치는 겹친 부분에 함께 찍힌 패턴으로 맞춥니다.',
          at: 'maskE', ph: 'all', data: 'order' },
        { t: '사진마다 그 자리의 설계를 잘라 낸 작은 OASIS 파일이 있습니다. 파일 좌표의 원점은 사진 중심이고, ==파일 이름의 번호로 사진과 짝지어집니다==.',
          at: 'maskE', ph: 'one', pic: 'files' }
      ],
      terms: [
        ['SEM', '주사 전자 현미경. 전자빔으로 표면을 훑어 사진을 만듭니다.'],
        ['스테이지', '마스크를 올려 옮기는 장치. 사진마다 찍은 스테이지 위치가 메타데이터에 남습니다.'],
        ['OASIS', '마스크 설계를 담는 파일 형식(.oas).']
      ],
      more: [
        '데이터 폴더에는 사진(*.jpg), 메타데이터 CSV, ContourCAD 폴더 안의 OASIS 파일이 있습니다. 이름이 SA로 시작하고 끝의 번호가 사진 이름(CD 번호)의 번호와 같은 OASIS 파일이 그 사진의 설계입니다.',
        'CSV는 UTF-8 또는 cp949일 수 있고, 한 폴더에 여러 개면 합친 뒤 똑같은 줄을 지웁니다. 패턴 매칭이 실패해 같은 자리를 두 번 찍은 경우에는 번호가 큰 쪽, 즉 나중에 찍은 사진을 씁니다. 사진 중심이 1 nm보다 가까운 두 기록은 사진을 불러오기 전에 거부합니다.',
        '사진 대신 이미 분석한 윤곽선 CSV가 들어오는 폴더도 있습니다. 사진마다 파일 하나, 컨택마다 설계 중심과 SEM 중심이 한 줄에 있어서, 설계와 SEM을 다시 짝짓지 않습니다. 메타데이터가 없으므로 사진의 영역은 설계 중심들을 감싸는 상자에 25 nm 여유를 더해 정합니다.',
        '사진은 8비트 흑백 JPEG입니다. JPEG는 손실 압축이어서 서브픽셀 중심이 조금 치우칠 수 있습니다. 파일은 Windows의 한글 경로에서도 읽히도록 np.fromfile과 cv2.imdecode로 읽습니다.'
      ],
      src: ['spec'] },

    { id: 'detect', short: '컨택 찾기', group: G[1], name: '사진마다 컨택의 중심을 서브픽셀 단위로 찾습니다',
      brief: '사진 한 장에서 컨택 영역을 찾고, 그 경계를 픽셀보다 작은 단위로 다듬은 뒤 중심을 계산합니다. 사진마다 따로 계산하므로 여러 프로세스가 사진을 나눠 맡습니다.',
      note: '컨택의 모양과 밝기, 잡음은 설명을 위해 그린 것입니다. 사진의 컨택은 실제보다 훨씬 적게 그렸습니다.',
      dir: 'detect', ph: 'raw', emph: 'tiles', view: 'tile', place: 'tiles',
      beats: [
        { t: 'SEM 사진에서 컨택 홀은 ==어두운 구멍과 그 둘레의 밝은 띠==로 보입니다. 기본 설정은 이런 사진을 가정합니다.',
          at: 't6E', ph: 'raw', look: [['사진 6', 't6N', 'n']] },
        { t: '사진을 살짝 흐리게 한 뒤 **오츠 문턱값**(Otsu threshold)으로 어두운 픽셀과 밝은 픽셀을 나눕니다. ==이어진 어두운 영역 하나가 컨택 후보 하나==입니다.',
          at: 't6E', ph: 'mask', pic: 'otsu', deep: 'denoise' },
        { t: '사진 가장자리에 걸린 영역과 너무 작은 영역(기본 20픽셀 미만)은 버립니다. ==잘린 컨택은 중심이 틀리기== 때문입니다.',
          at: 'cut6', ph: 'drop', look: [['잘린 컨택', 'cut6', 'e']] },
        { t: '남은 영역마다 윤곽선의 점을 바깥쪽 수직 방향으로 따라가며 경계를 다시 찾습니다. ==내부 밝기와 밝은 띠 밝기의 한가운데==를 지나는 곳이 경계입니다.',
          at: 'zoomC', view: 'contact', ph: 'edge', pic: 'edgeProfile', deep: 'edge' },
        { t: '다듬은 윤곽선이 둘러싼 넓이의 무게중심이 컨택의 중심입니다. ==픽셀의 몇 분의 1 단위==까지 구하며, 이런 위치를 **서브픽셀**(sub-pixel) 위치라고 합니다.',
          at: 'zoomC', view: 'contact', ph: 'centre', deep: 'contours' },
        { t: '결과는 사진마다 컨택 중심의 픽셀 좌표 목록입니다. 픽셀 좌표는 왼쪽 위 픽셀의 중심이 원점이고, ==y가 아래쪽으로 커집니다==.',
          at: 't6E', ph: 'centres', look: [['x', 'pxX', 'n'], ['y', 'pxY', 'w']] }
      ],
      terms: [
        ['오츠 문턱값', '밝기 분포를 두 무리로 가장 잘 나누는 문턱값을 자동으로 고르는 방법.'],
        ['서브픽셀', '픽셀 하나보다 작은 단위의 위치.']
      ],
      more: [
        '검출은 features/contact.py의 detect_contacts가 합니다. 가우시안 흐림(기본 1.5픽셀) → 오츠 문턱값 → 연결된 영역 → 가장자리에 닿거나 min_area_px(20)보다 작은 영역 제거 순서입니다.',
        '검출 방법은 오츠(기본) 외에, 밝기를 세 무리로 나누는 3단계 오츠와, 밝은 띠를 경계로 삼아 띠가 아닌 영역을 후보로 삼는 band 방식이 있습니다. band 방식은 구멍이 배경보다 어두울 필요가 없습니다.',
        '경계를 다듬는 기본 규칙은 중간 밝기(mid-level)입니다. 검색 범위는 바깥 수직 방향으로 ±5픽셀(search_px)이고, 수직 방향은 양옆 3개 점으로 정합니다.',
        '합성 사진에서 잰 중심 오차는 약 0.03픽셀 RMS였습니다. 이것은 코드가 뜻대로 동작한다는 확인일 뿐, 실제 사진에서의 정확도를 뜻하지는 않습니다.'
      ],
      src: ['spec', 'otsu'] },

    // ---------- 사진 잇기 ----------
    { id: 'overlap', short: '겹친 곳 짝짓기', group: G[2], name: '사진을 찍은 위치에 놓고, 겹친 곳에서 같은 컨택을 짝짓습니다',
      brief: '픽셀 좌표를 nm로 바꾸고 사진마다 찍은 위치를 더하면 모든 컨택이 마스크 좌표에 놓입니다. 겹친 띠에서는 같은 컨택이 두 사진에 한 번씩 나오고, 그 두 점의 차이가 사진끼리의 위치 차이를 알려 줍니다.',
      note: '사진을 놓은 위치의 오차와 겹친 곳의 어긋남은 실제보다 크게 그렸습니다.',
      dir: 'overlap', ph: 'ties', emph: 'nominal', view: 'nominal', place: 'nominal',
      beats: [
        { t: '픽셀 좌표에 픽셀 크기를 곱하고, 원점을 사진 중심으로, y를 위쪽으로 바꾸면 사진 좌표(nm)가 됩니다. 여기에 ==메타데이터의 위치를 더해== 사진을 마스크 위에 놓습니다.',
          at: 'nomE', ph: 'drop', emph: 'place', view: 'place', pic: 'frames' },
        { t: '이웃한 사진은 가장자리의 좁은 띠가 겹칩니다. 이 **겹침 영역**에는 ==같은 컨택이 두 사진에 한 번씩== 찍혀 있습니다.',
          at: 'ovA', ph: 'strips', view: 'ovZoom', look: [['사진 6', 'nom6', 'w'], ['사진 11', 'nom10', 'e']] },
        { t: '그런데 두 점은 정확히 포개지지 않습니다. 사진을 놓은 위치에 오차가 있기 때문이고, ==두 점의 차이가 곧 두 사진의 위치 차이==입니다.',
          at: 'pairA2', ph: 'gap', view: 'ovZoom', data: 'gapA' },
        { t: '겹친 띠 안에서 ==서로가 서로의 가장 가까운 점이면서 정한 거리 안에 있는 점끼리만== 짝을 짓습니다. 이 짝이 **타이 포인트**(tie point)입니다.',
          at: 'pairA2', ph: 'ties', view: 'ovZoom', pic: 'mnn' },
        { t: '패턴이 일정한 간격으로 되풀이되면, 두 사진의 어긋남이 간격의 절반을 넘을 때 ==이웃한 컨택과 잘못 짝지어집니다==.',
          at: 'nomE', ph: 'ties', deep: 'slip' }
      ],
      terms: [
        ['겹침 영역', '이웃한 두 사진이 함께 찍은 띠 모양의 영역.'],
        ['타이 포인트', '두 사진에 함께 찍힌 같은 컨택의 짝. 두 사진을 잇는 근거가 됩니다.']
      ],
      more: [
        '좌표 변환은 모두 geometry/frames.py에서 합니다. 사진 좌표는 x_t = (x_px − x_c)·s, y_t = −(y_px − y_c)·s입니다(x_c, y_c는 사진 중심의 픽셀 좌표, s는 픽셀 크기). 사진과 설계의 방향은 같다고 확인되어 있어(뒤집힘·회전 없음), 사진 좌표가 곧 그 사진의 OASIS 파일 좌표입니다.',
        '짝을 짓는 거리의 상한은 연구용 앱에서 25 nm, MaskReg에서 max_match_nm = 100 nm가 기본입니다.',
        '같은 줄 안에서는 위아래 가장자리가, 이웃한 줄 사이에서는 왼쪽·오른쪽 가장자리가 겹치고, 네 사진이 함께 겹치는 모서리도 있습니다. 겹친 띠의 컨택은 몇 개뿐이어서, 가장자리에서 잘린 컨택을 빼면 한 줄만 남기도 합니다.',
        '이 단계에는 RANSAC을 쓰지 않습니다. 겹친 띠마다 컨택이 몇 개뿐이라 무작위 표본이 뜻이 없고, 잘못된 짝은 지우지 않고 잔차로 드러냅니다.'
      ],
      src: ['spec'] },

    { id: 'stitch', short: '스티칭', group: G[2], name: '모든 짝이 가장 잘 맞도록 사진을 한꺼번에 옮깁니다',
      brief: '사진마다 옮길 양을 미지수로 두고, 모든 겹침 영역의 어긋남이 가장 작아지는 값을 한 번에 구합니다. 기본 모델은 사진마다 평행 이동 하나입니다.',
      note: '사진을 옮긴 양과 남은 어긋남은 실제보다 크게 그렸습니다.',
      dir: 'stitch', ph: 'joined', emph: 'stitched', view: 'stitched', place: 'stitched',
      beats: [
        { t: '겹침 영역마다 타이 포인트들의 차이로 두 사진의 상대 이동을 구합니다. ==다른 짝들과 동떨어진 짝은 이 값을 구할 때만 뺍니다==.',
          at: 'stE', ph: 'before' },
        { t: '사진마다 옮길 양을 미지수로 두면 겹침 영역 하나가 식 하나(두 사진을 옮길 양의 차이 = 그 겹침에서 잰 어긋남)가 됩니다. 이 식들을 **최소제곱**(least squares)으로 ==한꺼번에 풀어== 모든 사진을 옮깁니다.',
          at: 'stE', ph: 'solve', pic: 'tieEq' },
        { t: '모든 사진을 똑같이 옮겨도 겹친 곳의 어긋남은 변하지 않아서, 이 식들만으로는 전체의 위치가 정해지지 않습니다. 그래서 ==옮긴 양의 평균을 0으로== 정합니다.',
          at: 'stE', ph: 'gauge', deep: 'models' },
        { t: '다 풀면 겹친 곳의 두 점이 거의 한 점이 됩니다. 남은 어긋남은 이음매의 품질로 보고하고, ==맞지 않는 겹침은 지우지 않고 표시합니다==.',
          at: 'pairA3', ph: 'joined', view: 'stZoom', data: 'gapA3' },
        { t: 'SEM 사진에는 모든 사진에 똑같이 생기는 작은 왜곡도 있습니다. 설정을 켜면 이 ==사진 안의 왜곡을 구해 스티칭 전에 뺍니다==.',
          at: 'stE', ph: 'joined', deep: 'intrafield' }
      ],
      terms: [
        ['스티칭', '여러 사진을 겹친 부분을 근거로 하나의 좌표계에 이어 붙이는 일.'],
        ['최소제곱', '식이 미지수보다 많을 때, 식들의 어긋남을 제곱해 더한 값이 가장 작아지는 해를 고르는 방법.']
      ],
      more: [
        '겹침 영역마다의 상대 이동은 overlap_fit.fit_overlap이 구합니다. 차이들의 중앙값에서 출발해, 잔차가 중앙값 잔차의 몇 배를 넘는 짝을 빼고 다시 구하기를 몇 번 되풀이합니다. 남은 짝의 RMS가 그 겹침의 잡음 수준입니다.',
        '전체 풀이(stitching.solve_tile_shifts)는 짝의 수로 가중한 최소제곱입니다. 서로 이어진 가장 큰 사진 무리만 풀고, 떨어진 사진은 위치를 비워 ‘스티칭되지 않음’으로 보고합니다. 실패는 조용히 넘어가지 않습니다.',
        '사진을 이을 겹침 영역을 고르는 방법(stitch_method)은 넷입니다. 모든 겹침을 쓰는 방법(기본), 찍은 순서의 이웃부터 잇는 방법, 사진을 한 장씩 놓는 방법, 어긋남의 지문으로 한 간격 밀림을 가리는 방법입니다.',
        '설계 쪽 OASIS 파일도 같은 방법으로 이어 붙입니다(평행 이동만). MaskReg의 Stitching 탭은 사진의 틀, 쓰인 겹침, 짝짓지 못한 겹침, 스티칭되지 않은 사진을 따로 보여 주고, 상태를 Error, Warning, OK로 매깁니다.'
      ],
      src: ['spec'] },

    // ---------- 설계와 비교 ----------
    { id: 'design', short: '설계 좌표', group: G[3], name: '설계 파일에서 컨택의 기준 위치를 꺼냅니다',
      brief: '사진마다 딸린 OASIS 파일에서 컨택의 설계 중심을 읽습니다. 파일 하나에 컨택이 여러 조각으로 나뉘어 저장되어 있어서, 조각을 합친 모양의 중심을 씁니다.',
      note: '조각의 모양과 수, 톤이 반전된 사진의 위치는 설명을 위해 정했습니다.',
      dir: 'design', ph: 'squares', emph: 'design', view: 'design', place: 'design',
      beats: [
        { t: 'OASIS 파일은 KLayout으로 읽습니다. 파일에는 컨택 하나가 ==사다리꼴 여러 개로 쪼개져== 들어 있어서, 맞닿거나 겹친 조각을 먼저 하나로 합칩니다.',
          at: 'desA', view: 'desZoom', ph: 'fracture', pic: 'fractures' },
        { t: '합친 모양마다 ==넓이의 무게중심==이 그 컨택의 설계 위치가 됩니다. 폭과 높이도 함께 기록합니다.',
          at: 'desA', view: 'desZoom', ph: 'merged' },
        { t: '파일의 원점은 사진 중심이므로 메타데이터의 위치를 더해 마스크 좌표로 옮깁니다. ==사진 테두리에 걸린 설계 컨택은 뺍니다==. SEM 쪽에서 잘린 컨택을 버린 것과 같은 이유입니다.',
          at: 'desE', ph: 'squares' },
        { t: '어떤 파일은 구멍 대신 ==구멍 둘레를 도형으로 그려 둡니다==(**톤 반전**). 파일만 보고는 알 수 없어서, 두 가지로 읽어 보고 SEM 컨택과 절반 이상 맞는 쪽을 고릅니다.',
          at: 'revT', ph: 'tone', pic: 'tone' }
      ],
      terms: [['톤 반전', '구멍이 아니라 구멍을 뺀 둘레를 도형으로 그린 설계. 구멍은 사진 테두리 안에서 도형을 뺀 부분입니다.']],
      more: [
        '읽기는 io/design.py의 read_contacts()가 합니다. 셀의 계층을 펼치고, 레이어의 모든 도형을 불(boolean) 합으로 합친 뒤, 합친 모양마다 구멍을 뺀 넓이의 중심을 계산합니다. OASIS는 구멍을 저장할 수 없어서, 구멍이 있는 도형은 폭 0의 절단선이 있는 외곽선 하나로 들어옵니다.',
        '측정 영역 전체를 담은 큰 설계 파일 하나가 아니라 사진마다 작은 파일을 읽습니다. 그래서 파일 크기보다 파일 수가 처리 시간을 좌우하고, 파일마다 드는 고정 비용을 줄이는 쪽으로 만들었습니다.',
        '톤은 사진마다 정합니다. 정상 톤으로 읽어 SEM 컨택의 50% 이상이 설계 컨택과 짝지어지면 정상 톤, 아니면 반전 톤으로 읽어 50%에 이르면 반전 톤, 둘 다 아니면 그 사진에 표시를 남깁니다.',
        'MaskReg는 도형이 든 레이어를 컨택 레이어로 자동으로 고릅니다.'
      ],
      src: ['spec', 'klayout'] },

    { id: 'match', short: '설계와 짝짓기', group: G[3], name: 'SEM 컨택마다 짝이 되는 설계 컨택을 찾습니다',
      brief: '이어 붙인 SEM 컨택을 설계 컨택 위에 겹쳐 놓고 컨택마다 설계 짝을 찾습니다. 짝을 지은 뒤의 차이(SEM − 설계)가 오차 계산의 출발점입니다.',
      note: '차이를 나타내는 화살표와 사진의 이동은 실제보다 크게 그렸습니다.',
      dir: 'match', ph: 'arrows', emph: 'pairs', view: 'pairs', place: 'pairs',
      beats: [
        { t: 'SEM 컨택을 설계에 겹쳐 놓으면 사진 하나가 통째로 수십 nm 밀려 있을 수도 있습니다. 그래서 사진마다 ==SEM − 설계 차이들이 가장 많이 가리키는 이동==을 먼저 찾습니다.',
          at: 'parE', ph: 'vote', pic: 'shiftVote' },
        { t: '그 이동만큼 옮긴 뒤 ==서로 가장 가까운 SEM 컨택과 설계 컨택==을 짝짓습니다. 이동은 짝을 고르는 데만 쓰고, 차이는 옮기기 전의 위치로 잽니다.',
          at: 'parA', view: 'parZoom', ph: 'pair' },
        { t: '두 사진에 찍힌 컨택은 관측이 둘입니다. 설계 위치가 5 nm 안에 드는 관측들을 ==컨택 하나로 합쳐 평균을 냅니다==(**병합**).',
          at: 'parA', view: 'parZoom', ph: 'merge' },
        { t: '이제 컨택마다 SEM − 설계의 차이가 있습니다. 이 차이에는 ==마스크의 오차와 측정 쪽의 오차가 함께== 들어 있습니다.',
          at: 'parE', ph: 'arrows' }
      ],
      terms: [['병합', '같은 컨택을 여러 사진에서 잰 관측을 하나로 합치는 일.']],
      more: [
        '이동 찾기는 matching.match_with_shift가 합니다. 정한 범위 안의 모든 SEM − 설계 차이가 이동 하나씩에 표를 던지고, 표를 많이 받은 후보들을 짝의 수와 어긋난 컨택 수로 다시 비교합니다. 다른 후보보다 어긋남이 2개 이상 적은 후보가 없으면 ‘비김’으로 두고, 이웃 사진들의 이동에 가장 가까운 후보를 고릅니다.',
        'MaskReg는 스티칭이 놓은 자리에서 사진을 한 장씩 짝짓습니다. 이미 짝지은 이웃이 있으면 그 이웃들의 SEM − 설계 중앙값을 출발점으로 삼으므로, 여러 사진에 걸쳐 쌓인 배율 오차를 아핀 없이도 따라갑니다.',
        'SEM 정렬이 실패해 설계가 몇 µm 떨어진 드문 경우를 위해, 전체에 공통인 이동 하나를 찾는 재정렬이 있습니다(기본은 꺼짐).',
        '병합할 때 관측을 묶는 기준은 설계 위치뿐이고, SEM 위치는 쓰지 않습니다. 관측 수와 흩어짐도 함께 남깁니다.'
      ],
      src: ['spec'] },

    { id: 'drift', short: '드리프트', group: G[3], name: '줄마다 다르게 흐른 드리프트를 아핀보다 먼저 걷어 냅니다',
      brief: '사진을 찍는 동안 측정 위치가 조금씩 흐르면, 행마다 평균 낸 오차가 직선에서 휘어집니다. 아핀 변환은 직선 모양의 오차만 없앨 수 있으므로, 휜 부분은 아핀보다 먼저 줄마다 뺍니다. 연구용 앱의 단계이며 MaskReg에는 없습니다.',
      note: '세 개의 울타리는 줄마다 dx의 행 평균을 높이로 나타냅니다. 휜 모양과 크기는 설명을 위해 정했습니다.',
      dir: 'drift', ph: 'rows', emph: 'drift', view: 'drift', place: 'drift',
      beats: [
        { t: '같은 높이(y)의 컨택들을 한 행으로 묶어 오차를 평균 내고 y를 따라 그립니다. 오차가 아핀뿐이라면 ==이 **행 평균**은 직선==이 됩니다.',
          at: 'drE', ph: 'rows', look: [['줄 1', 'fenceS0', 'n'], ['줄 2', 'fenceS1', 'n'], ['줄 3', 'fenceS2', 'n']] },
        { t: '실제로는 줄마다 휜 곡선이 나옵니다. 줄들은 서로 다른 시간에 찍혀 ==줄마다 다르게 흘렀기== 때문이고, 이런 휨은 어떤 아핀으로도 없앨 수 없습니다.',
          at: 'fence2', ph: 'bend' },
        { t: '줄마다 곡선을 부드럽게 맞추고, 모든 줄을 지나는 직선 하나를 따로 구합니다. ==곡선에서 직선을 뺀 휨==만 그 줄의 좌표에서 뺍니다.',
          at: 'fence2', ph: 'subtract', pic: 'bendMinusLine' },
        { t: '직선 부분은 남겨 마지막 아핀에 맡깁니다. ==드리프트를 빼기 전에는 어떤 아핀도 맞추지 않는다==는 것이 이 저장소의 규칙입니다.',
          at: 'drE', ph: 'done' },
        { t: '다만 창 길이(노트북 기본 40 µm)에 걸쳐 천천히 변하는 진짜 마스크 오차도 ==드리프트와 구별되지 않아== 함께 빠집니다.',
          at: 'drE', ph: 'done' }
      ],
      terms: [
        ['드리프트', '측정하는 동안 측정 위치가 시간에 따라 조금씩 흘러가는 현상.'],
        ['행 평균', '설계 y가 같은 컨택들의 오차 평균. y를 따라 그려 경향을 봅니다.']
      ],
      more: [
        '줄마다의 드리프트는 찍은 순서대로 이은 결과에서 구합니다. 먼저 찍은 순서의 이웃끼리만 잇고(같은 줄의 이웃과, 줄이 바뀌는 곳의 사진), 줄마다 곡선과 모든 줄의 공통 직선을 구해 휨을 뺀 뒤, 모든 겹침으로 다시 잇고 RANSAC과 이동 창을 계산합니다.',
        '곡선은 각 행에서 ±창/2 안의 행들로 가중 직선을 맞춰 그 행의 값을 취하는 국소 맞춤입니다. dx와 dy를 따로, 각각 행의 y만의 함수로 고칩니다. 측정 영역 전체에 곡선 하나를 쓰는 방법도 있습니다.',
        '줄의 경계는 사진 중심 x의 간격으로 찾습니다. 정렬한 간격 사이의 비가 STRIPE_BREAK = 10 이상 벌어지는 곳에서 새 줄이 시작됩니다.',
        '아핀을 먼저 맞추지 않는 이유: 처음 데이터에 아핀을 맞추면, 어떤 역할이든 진짜 패턴 오차의 일부를 그 아핀이 흡수할 수 있기 때문입니다. 전체 아핀은 마지막의 RANSAC 하나뿐입니다.',
        '알려진 문제: 짝짓지 못한 사진 하나가 찍은 순서의 사슬을 끊으면, 가장 큰 조각만 이어지고 나머지는 처음 위치에 남습니다(docs/OPEN.md).'
      ],
      src: ['spec', 'open'] },

    { id: 'ransac', short: 'RANSAC 아핀', group: G[3], name: 'RANSAC으로 측정 쪽의 아핀 오차를 찾습니다',
      brief: 'SEM의 배율이나 회전이 조금만 틀려도 오차가 영역 전체에 일정한 규칙으로 커집니다. RANSAC은 무작위로 고른 컨택 세 개로 아핀을 만들어 보기를 되풀이해, 결함 패턴에 끌려가지 않는 아핀을 고릅니다.',
      note: '아핀의 크기, 표본과 인라이어 수는 설명을 위해 정한 값입니다. 격자의 휨은 실제보다 훨씬 크게 그렸습니다.',
      dir: 'ransac', ph: 'warp', emph: 'ransac', view: 'ransac', place: 'ransac',
      beats: [
        { t: '배율·회전·직교성이 조금씩 틀린 측정은 ==좌표 전체를 한 가지 규칙으로 늘이고 돌립니다==. 이런 변환을 **아핀 변환**(affine transform)이라고 합니다.',
          at: 'raE', ph: 'warp' },
        { t: '아핀 변환은 숫자 6개로 정해지고, 컨택 한 쌍이 식 2개를 줍니다. 그래서 ==무작위로 고른 세 쌍==이면 아핀 하나가 정확히 정해집니다.',
          at: 'tri', ph: 'sample', pic: 'triangle' },
        { t: '그 아핀을 모든 컨택에 적용해, 설계와의 차이가 **τ** = 0.5 nm 안인 컨택을 셉니다. 이런 컨택이 **인라이어**이고, ==가장 많이 센 아핀==이 남습니다.',
          at: 'raE', ph: 'iterate', data: 'iter', deep: 'iters' },
        { t: '결함이 있는 컨택은 좋은 아핀으로도 0.5 nm 안에 들지 않아 **아웃라이어**로 남습니다. 그래서 ==결함이 아핀을 끌어당기지 못합니다==. 다른 빨간 점은 잡음이 커서 0.5 nm를 넘은 컨택입니다.',
          at: 'raB', ph: 'best', data: 'outl' },
        { t: '끝으로 인라이어 전부로 아핀을 최소제곱으로 다시 맞춰 최종 아핀 G를 얻고, ==G를 아웃라이어까지 모든 컨택에 적용합니다==.',
          at: 'raE', ph: 'refit', deep: 'window' }
      ],
      terms: [
        ['아핀 변환', '이동, 배율, 회전, 기울어짐(직교성)을 합친 1차 좌표 변환. 직선은 직선으로, 평행선은 평행선으로 옮깁니다.'],
        ['RANSAC', '무작위로 뽑은 최소 표본으로 모델을 만들고, 가장 많은 데이터가 맞는 모델을 고르는 방법(random sample consensus).'],
        ['τ', 'RANSAC에서 인라이어로 셀 차이의 상한. 이 저장소에서는 0.5 nm로 고정합니다.'],
        ['인라이어', 'τ 안에 드는 컨택. 아핀을 맞추는 데 씁니다.'],
        ['아웃라이어', 'τ를 넘는 컨택. 아핀을 맞출 때만 빠지고, 보고에는 그대로 남습니다.']
      ],
      more: [
        '구현은 fitting/ransac.py이고, 병합한 컨택에 대해 계산합니다. 변환은 설계 중심을 기준점으로 삼아 적용합니다. 인라이어 수가 같으면 인라이어 차이의 합이 작은 쪽을 고르고, 다시 맞추기는 인라이어가 더 바뀌지 않을 때까지 최대 3번 되풀이합니다.',
        '인라이어는 제대로 만들어진 패턴이라고 봅니다. 그래서 G는 측정 쪽의 오차(배율, 스테이지, 왜곡)만 나타내고, G를 모든 점에 적용하면 측정 오차가 걷힌 자리에 아웃라이어가 큰 오차로 드러납니다.',
        'RANSAC은 SEM과 설계를 맞추는 이 단계에서만 씁니다. 사진을 잇는 스티칭에는 쓰지 않습니다. 연구용 앱의 RANSAC 모니터 탭에서 반복 과정을 실시간으로 볼 수 있습니다.',
        '정밀도의 참고값: 중심 잡음이 약 0.2 nm일 때 아핀 성분은 잡음 / (영역의 표준편차 · √N) 정도로만 정해집니다. 사양서의 예로 0.7 µm 합성 사진 한 장이면 약 100 ppm, 컨택 40,000개의 35 µm 영역이면 약 0.1 ppm입니다.'
      ],
      src: ['spec', 'ransac81'] },

    // ---------- 보고 ----------
    { id: 'report', short: '오차 보고', group: G[4], name: '아핀을 뺀 나머지를 컨택마다의 오차로 보고합니다',
      brief: 'G를 적용한 SEM 위치에서 설계 위치를 뺀 값이 이 저장소가 보고하는 레지스트레이션 오차입니다. 아웃라이어까지 모든 컨택의 오차를 지도와 행·열 평균, 통계로 보여 줍니다.',
      note: '오차 화살표와 막대는 실제보다 크게 그렸고, 값은 설명을 위해 정했습니다.',
      dir: 'report', ph: 'arrows', emph: 'report', view: 'report', place: 'report',
      beats: [
        { t: 'G를 적용한 SEM 위치에서 설계 위치를 뺀 값이 ==컨택마다의 레지스트레이션 오차==입니다. 아웃라이어도 빠짐없이 보고하며, 결함은 긴 화살표로 드러납니다.',
          at: 'reE', ph: 'arrows', data: 'errAB' },
        { t: '화살표 지도는 오차의 방향과 크기를, dx·dy 지도는 ==성분마다의 값을 색으로== 보여 줍니다. 그림은 dx 지도입니다.',
          at: 'reE', ph: 'heat' },
        { t: '지도 오른쪽에는 행마다의 평균을, 아래에는 열마다의 평균을 둡니다. ==y나 x를 따라 변하는 경향==이 여기서 드러납니다.',
          at: 'rowWall', ph: 'profiles', view: 'reWalls', look: [['행 평균', 'rowWall', 'n'], ['열 평균', 'colWall', 's']] },
        { t: 'G의 성분(이동, 배율, 회전, 직교성)은 측정 쪽의 오차로 따로 적습니다. 마스크 자체의 선형 오차는 ==측정 쪽의 오차와 구별되지 않아== G에 함께 들어갑니다.',
          at: 'reE', ph: 'arrows', pic: 'decompose' },
        { t: '통계는 x, y 성분마다 평균, 표준편차 σ, 3σ, 최대 |r|와 개수이고, 사진마다의 통계도 냅니다. 결과는 ==실행 파일(.npz)로 저장==되어 다시 열 수 있습니다.',
          at: 'reE', ph: 'heat', data: 'stats', deep: 'views' }
      ],
      terms: [
        ['dx, dy', '오차의 x 성분과 y 성분(nm).'],
        ['3σ', '표준편차의 세 배. 마스크 위치 정밀도를 나타낼 때 흔히 쓰는 값.']
      ],
      more: [
        '오차는 registration.registration_error() 한 곳에서 SEM − 설계로 계산합니다. RANSAC 결과의 잔차는 인라이어와 아웃라이어 모두의 G(SEM) − 설계입니다.',
        'G의 성분은 geometry/affine.py의 report_terms()가 보고용으로 풀어 씁니다. 이동은 nm, 배율은 ppm(= nm/mm), 회전과 직교성은 도(°)이고, 성분마다 그 성분만으로 가장 먼 컨택이 얼마나 움직이는지도 함께 씁니다.',
        'MaskReg는 데이터 폴더에 MaskReg_analysis.npz를 자동으로 저장하고 이전 결과 5개를 남깁니다. 결과를 바꾸는 변경은 ANALYSIS 번호를, 옛 파일을 못 읽게 하는 변경은 FORMAT 번호를 올립니다.',
        '다른 장비에서 잰 같은 마스크의 결과(X, Y, dX, dY 텍스트 파일)를 불러와 지도와 행 평균에 겹쳐 비교할 수 있습니다. 그 파일의 부호 규칙을 모르므로 파일마다 부호를 뒤집을지 묻습니다.'
      ],
      src: ['spec'] },

    // ---------- 정리 ----------
    { id: 'recap', short: '전체 정리', group: G[5], name: '사진에서 오차까지의 전체 흐름',
      brief: '사진마다 컨택 중심을 찾고, 겹친 곳으로 사진을 이어 붙인 뒤, 설계와 짝지어 드리프트와 아핀을 차례로 걷어 내면 컨택마다의 오차가 남습니다.',
      note: '3D 모델의 값은 모두 설명을 위해 정한 것입니다.',
      dir: 'recap', ph: 'flow', emph: 'all', view: 'all', place: null,
      beats: [
        { t: '아래 두 층에서는 SEM이 영역을 겹치게 나눠 찍고, 사진마다 컨택의 ==서브픽셀 중심==을 찾습니다.',
          at: 'tilesE', view: 'recapLow', emph: 'recapLow', ph: 'low' },
        { t: '그 위 두 층에서는 사진을 찍은 위치에 놓고, 겹친 곳의 타이 포인트로 ==모든 사진을 한꺼번에 옮겨== 이어 붙입니다.',
          at: 'stE', view: 'recapMid', emph: 'recapMid', ph: 'mid' },
        { t: '이어서 설계 컨택과 짝지어 SEM − 설계를 구하고, ==줄마다의 드리프트를 먼저 뺍니다==.',
          at: 'drE', view: 'recapHigh', emph: 'recapHigh', ph: 'high' },
        { t: 'RANSAC이 결함에 끌려가지 않는 아핀 G를 찾아 측정 쪽 오차를 걷어 내면, ==남은 차이가 컨택마다의 레지스트레이션 오차==입니다.',
          at: 'reE', view: 'recapTop', emph: 'recapTop', ph: 'top' },
        { t: '컨택 A는 두 사진에 찍혀 사진을 잇는 근거가 되었고, 끝에서는 ==다른 컨택과 같은 기준으로 오차 하나를 얻었습니다==.',
          at: 'towerE', ph: 'laneA', emph: 'flowA', look: [['컨택 A', 'maskA', 'w'], ['A의 오차', 'reA', 'w']] }
      ],
      terms: [],
      more: [
        '처리 단계는 사양서의 S1–S8에 대응합니다. 설계 읽기(S1), 컨택 찾기(S2), 처음 위치에 놓기(S3), 겹친 곳 짝짓기(S4), 스티칭(S5), 설계와 짝짓기(S6), RANSAC 아핀(S7), 오차 보고(S8)이고, 드리프트 보정은 S8의 설명에 있는 연구용 흐름의 단계입니다.',
        '각 단계는 평범한 데이터를 받아 평범한 데이터를 내는 함수여서 따로 실행하고 시험할 수 있습니다. 시험은 합성 사진으로 하며, 합성 사진은 코드가 뜻대로 동작하는지를 확인할 뿐 실제 사진에서의 성능을 보여 주지는 않습니다.'
      ],
      src: ['spec'] }
  ];
