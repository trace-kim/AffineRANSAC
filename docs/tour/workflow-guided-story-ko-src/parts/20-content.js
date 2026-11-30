  // ---------- content ----------
  // Plain data and pure helpers only: the build evaluates the 18 and 2x parts on their own to check them and
  // to write the static text version. In text, **…** marks a term where it is introduced, and ==…== the one
  // phrase of a beat the reader should hold on to (at most one per beat). Numbers of the running example are
  // taken from 18-data.js (NUM, vec …), never typed in.
  const FONT = "'Pretendard','Apple SD Gothic Neo','Malgun Gothic','맑은 고딕','Noto Sans KR',system-ui,sans-serif";

  // Sources: [label, url]. The repository's own documents are linked relative to this page (docs/tour/).
  const SOURCES = {
    spec: ['AffineRANSAC 사양서(docs/SPEC.md): 좌표계, 입력, 처리 단계 S1–S8, RANSAC, 아핀 모델', '../SPEC.md'],
    decisions: ['AffineRANSAC 결정 기록(docs/DECISIONS.md): 동작이 바뀐 내용과 이유', '../DECISIONS.md'],
    open: ['AffineRANSAC 미결 사항과 알려진 문제(docs/OPEN.md)', '../OPEN.md'],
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

  // Which program runs which step (spec, "Release app MaskReg" and the notebook flow). Shown in "근거와 한계"
  // and in the static text: [step, research app and notebooks, MaskReg].
  const FLOWS = [
    ['이미지에서 컨택홀 중심 찾기', '수행', '수행'],
    ['스티칭', '수행 (방법 4가지)', '수행 (같은 4가지)'],
    ['이미지 안의 왜곡 보정', '보정한 결과를 따로 계산해 비교', '선택 사항 (기본값: 끔)'],
    ['설계와 짝짓기', '이미지를 기록된 위치에 놓은 상태에서', '스티칭한 위치에서 이미지별로'],
    ['드리프트 보정', '수행 (전체 또는 스트라이프별)', '수행하지 않음'],
    ['RANSAC 아핀', '수행', '수행하지 않음'],
    ['이동 창 아핀', '수행 (RANSAC과 비교하는 용도)', '수행 (스트라이프별, 보고하는 오차)'],
    ['윤곽선 패턴', '지원하지 않음', '스티칭까지 지원']
  ];

  // The tour. One chapter per level of the 3D model, in the order the data passes them (bottom to top),
  // so that a click on a level opens the chapter about it. Every chapter is told the same way: what is
  // in the way, what the step does about it, what there is afterwards. Two contacts are followed: A, which
  // two images share, and B, which the example made about 4 nm off.
  //   beat: t   one idea in one or two sentences, shown in a note inside the 3D view beside the part it
  //             describes; at: the anchor the note is placed beside;
  //         side  the side of the subject the note takes ('e', 'n', 'w') instead of the one the layout chooses;
  //         view / dir / ph / emph   camera view, director, phase and emphasis set (default: the chapter's);
  //         look  part names pinned to the model [[text, anchor, side]]; data: a set of live values (DATA);
  //         pic / pb  a close-up drawn in the note where the 3D model cannot show the idea, and its stage;
  //         deep  the deep dive (DEEP) this beat offers.
  //   brief: why the step is there and what it does, shown in the card through the whole chapter;
  //   io: [what goes in, what comes out], shown under the brief; note: what is illustrative;
  //   terms: [term, definition]; more: details behind 자세히; src: keys of SOURCES; place: the level.
  const G = ['들어가며', '이미지에서 좌표로', '이미지 잇기', '설계와 비교', '측정 오차 보정', '결과', '정리'];
  const CHAPTERS = [
    // ---------- 들어가며 ----------
    { id: 'intro', short: '측정 대상', group: G[0], name: '패턴이 설계 위치에서 벗어난 양을 패턴마다 구합니다',
      brief: '포토마스크의 패턴은 설계 데이터가 정한 위치에 만들어져야 하지만, 실제로는 nm 단위로 벗어납니다. 이 투어는 SEM 이미지에서 그 벗어난 양을 구하기까지의 과정을 순서대로 설명합니다.',
      io: ['겹치게 찍은 SEM 이미지, 설계 데이터', '패턴마다의 레지스트레이션 오차'],
      note: '이미지 ' + NUM.images + '장, 컨택홀 ' + NUM.holes + '개와 화면의 모든 수치는 설명을 위해 만든 예입니다. 오차는 실제보다 훨씬 크게 그렸습니다.',
      dir: 'intro', ph: 'tower', emph: 'all', view: 'all', place: null,
      beats: [
        { t: '포토마스크에는 웨이퍼로 옮겨질 회로 패턴이 새겨져 있습니다. 이 예의 패턴은 일정한 간격으로 늘어선 작은 구멍, **컨택홀**(contact hole)입니다.',
          at: 'maskE', view: 'maskTop', ph: 'plain', emph: 'mask' },
        { t: '패턴은 설계 데이터가 정한 위치에 있어야 하지만, 실제로 만들어진 패턴은 그 위치에서 조금 벗어납니다. ==벗어난 방향과 거리가 **레지스트레이션 오차**==(registration error)입니다.',
          at: 'maskB', view: 'maskB', ph: 'offset', emph: 'mask', look: [['설계 위치', 'desOutB', 'n'], ['실제로 만들어진 컨택홀', 'maskB', 's']] },
        { t: '이 오차는 nm 단위여서 전자현미경(**SEM**)으로 측정합니다. SEM 이미지 한 장에 담기는 영역은 폭이 수 µm뿐이므로, ==측정 영역을 여러 장으로 나눠 찍어야 합니다==.',
          at: 'maskE', view: 'maskTop', dir: 'acquire', ph: 'all', emph: 'mask', pic: 'scaleGap' },
        { t: '나눠 찍은 이미지에서 오차를 구하려면 두 가지 일을 해야 합니다. 이미지들을 ==하나의 좌표로 이어 붙이는 일==과, 설계와 비교하면서 측정 장비가 보탠 오차를 덜어 내는 일입니다.',
          at: 'towerE', ph: 'halves', data: 'halves' },
        { t: '3D 모델은 이 과정을 아래에서 위로 쌓은 것입니다. 아홉 층 모두 마스크의 같은 영역이며, 층마다 그 단계까지 처리한 결과가 놓여 있습니다.',
          at: 'towerE', data: 'levels' },
        { t: '설명은 컨택홀 A와 B를 따라 진행합니다. ==A는 두 이미지가 겹치는 자리에 있어 두 번 찍히고==, B는 앞에서 확대해 본 컨택홀로 설계 위치에서 ' + NUM.bTrue + ' nm 벗어나 있습니다.',
          at: 'towerE', ph: 'lanes', emph: 'flowA', data: 'lanes' }
      ],
      terms: [
        ['레지스트레이션 오차', '패턴의 실제 위치가 설계 위치에서 벗어난 양. 이 저장소는 측정한 위치에서 설계 위치를 뺀 값(SEM − 설계)으로 계산합니다.'],
        ['컨택홀', '마스크 위의 작은 구멍 모양 패턴. 이 저장소가 기본으로 다루는 패턴이며, 다른 모양은 윤곽선으로 다룹니다.']
      ],
      more: [
        '이 저장소의 프로그램은 두 가지입니다. 연구용 앱과 노트북은 이 투어의 단계를 모두 수행합니다. 배포용 프로그램인 MaskReg는 스티칭과 설계 비교까지는 같고, 8·9단계(드리프트 보정, RANSAC 아핀) 대신 스트라이프별 이동 창 아핀으로 오차를 구합니다. 9단계의 ‘더 깊이 보기’에서 설명합니다.',
        '오차의 부호는 SEM − 설계입니다. 사양서는 이 부호를 잠정적인 것으로 적어 두었습니다(§13의 8번).',
        '설명의 기준은 사양서(docs/SPEC.md)입니다. 동작이 바뀐 이유는 결정 기록(docs/DECISIONS.md)에, 아직 실제 데이터로 확인하지 못한 기능과 알려진 문제는 docs/OPEN.md에 있습니다.'
      ],
      src: ['spec', 'decisions', 'open'] },

    // ---------- 이미지에서 좌표로 ----------
    { id: 'acquire', short: '나눠 찍기', group: G[1], name: '측정 영역을 겹치게 나눠 찍습니다',
      brief: 'SEM은 스테이지로 마스크를 옮겨 가며 측정 영역을 한 장씩 찍습니다. 이웃한 이미지를 조금씩 겹쳐 두는 것이 뒤에 나올 스티칭의 전제입니다.',
      io: ['마스크의 측정 영역', 'SEM 이미지, 이미지마다의 위치 기록과 설계 조각'],
      note: '이미지 ' + NUM.images + '장(스트라이프 3개 × 4장)으로 줄여 그렸습니다. 기록된 위치와 실제 위치의 차이는 크게 과장했습니다.',
      dir: 'acquire', ph: 'scan', emph: 'mask', view: 'mask', place: 'mask',
      beats: [
        { t: '**스테이지**가 마스크를 옮기고 SEM이 한 자리씩 찍습니다. 이웃한 이미지는 가장자리가 조금씩 겹치도록 찍는데, ==겹친 부분에 두 번 찍힌 패턴==이 나중에 이미지를 잇는 단서가 됩니다.',
          at: 'maskE', ph: 'scan' },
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
        '이미지 대신 이미 분석된 윤곽선 CSV가 들어 있는 폴더도 읽을 수 있습니다. 이 경우 컨택홀마다 설계 중심과 SEM 중심이 한 줄에 함께 있어서, 설계와 짝짓는 과정이 필요 없습니다.',
        'SEM 이미지는 8비트 흑백 JPEG입니다. JPEG은 손실 압축이므로 픽셀보다 작은 단위의 위치에 작은 치우침을 만들 수 있습니다.'
      ],
      src: ['spec'] },

    { id: 'detect', short: '중심 찾기', group: G[1], name: '이미지마다 컨택홀의 중심을 픽셀보다 정밀하게 찾습니다',
      brief: '위치를 비교하려면 이미지 속의 패턴을 좌표로 바꿔야 합니다. 컨택홀마다 윤곽선을 구하고 그 중심을 좌표로 삼습니다. 이 계산은 이미지마다 따로 합니다.',
      io: ['SEM 이미지 한 장', '컨택홀 중심의 좌표 목록 (픽셀 단위)'],
      note: '컨택홀의 모양과 밝기, 잡음은 설명을 위해 그린 것입니다. 이미지 한 장을 256 × 256픽셀로 그렸으므로 픽셀이 실제보다 큽니다.',
      dir: 'detect', ph: 'raw', emph: 'tiles', view: 'tile', place: 'tiles',
      beats: [
        { t: 'SEM 이미지에서 컨택홀은 어두운 구멍으로, 구멍의 가장자리는 밝은 띠로 보입니다. 위치를 비교하려면 이 밝기 무늬에서 ==컨택홀마다 좌표 하나==를 얻어야 합니다.',
          at: 't6E', ph: 'raw', look: [['이미지 6', 't6N', 'n']] },
        { t: '먼저 밝기 **임계값**을 기준으로 어두운 픽셀만 골라냅니다. 서로 붙어 있는 ==어두운 픽셀 한 덩어리가 컨택홀 하나==입니다.',
          at: 't6E', ph: 'mask', pic: 'otsu', deep: 'denoise' },
        { t: '이미지 가장자리에 걸린 컨택홀은 제외합니다. ==일부만 찍힌 모양으로는 중심을 구할 수 없기== 때문입니다.',
          at: 'cut6', ph: 'drop', look: [['가장자리에 걸린 컨택홀', 'cut6', 'e']] },
        { t: '컨택홀 A를 확대하면, 골라낸 영역의 경계는 픽셀을 따라 계단 모양입니다. 재려는 오차는 픽셀 하나보다 작을 수 있으므로 ==경계를 픽셀보다 정밀하게== 다시 정해야 합니다.',
          at: 'zoomC', view: 'contact', ph: 'stair' },
        { t: '경계의 점마다 경계를 가로지르는 방향으로 밝기를 읽습니다. 구멍 안의 어두운 밝기에서 밝은 띠의 밝기로 올라가는 도중, ==중간 밝기가 되는 지점==을 새 경계로 정합니다.',
          at: 'zoomC', view: 'contact', ph: 'edge', pic: 'edgeProfile', deep: 'edge' },
        { t: '이렇게 다듬은 경계가 **윤곽선**(contour)이고, 윤곽선이 둘러싼 영역의 무게중심이 컨택홀의 중심입니다. 윤곽선의 모든 점이 함께 정하는 값이어서 ==픽셀 하나보다 훨씬 정밀합니다==.',
          at: 'zoomC', view: 'contact', ph: 'centre', deep: 'contours' },
        { t: '모든 이미지에 같은 계산을 합니다. 결과는 이미지마다의 중심 좌표 목록이며, 아직은 ==그 이미지 안에서만 통하는 픽셀 좌표==입니다.',
          at: 'tilesE', view: 'tiles', ph: 'centres' }
      ],
      terms: [
        ['임계값', '밝은 픽셀과 어두운 픽셀을 나누는 기준 밝기. 기본 설정은 밝기 분포를 두 무리로 가장 잘 나누는 값을 자동으로 고릅니다(Otsu 방법).'],
        ['윤곽선', '패턴의 경계를 따라 이은 점들(contour).']
      ],
      more: [
        '기본 순서는 가우시안 블러(1.5픽셀) → 임계값(Otsu) → 연결된 영역 찾기 → 가장자리에 닿았거나 너무 작은 영역(기본 20픽셀 미만) 제외 → 경계 다듬기입니다.',
        '후보를 찾는 방법은 세 가지입니다. 기본인 Otsu, 밝기를 세 무리(구멍, 배경, 밝은 띠)로 나누는 3단계 Otsu, 밝은 띠를 먼저 찾아 그 띠가 둘러싼 영역을 후보로 삼는 band 방식입니다. band 방식은 구멍 안이 배경보다 어둡지 않아도 됩니다.',
        '픽셀 좌표는 왼쪽 위 픽셀의 중심이 원점이고, y가 아래쪽으로 커집니다.',
        '합성 이미지로 확인한 중심 오차는 약 0.03픽셀(RMS)입니다. 이 값은 코드가 의도대로 동작한다는 확인일 뿐이며, 실제 이미지에서의 정확도를 뜻하지 않습니다.'
      ],
      src: ['spec', 'otsu'] },

    // ---------- 이미지 잇기 ----------
    { id: 'overlap', short: '겹침 영역', group: G[2], name: '이미지를 기록된 위치에 놓으면 겹친 곳에서 어긋남이 드러납니다',
      brief: '이미지마다 따로 구한 좌표를 하나의 마스크 좌표로 옮깁니다. 이웃한 이미지가 겹치는 영역에 두 번 찍힌 컨택홀이, 이미지끼리의 위치가 얼마나 틀렸는지 알려 줍니다.',
      io: ['이미지마다의 픽셀 좌표, 기록된 위치', '마스크 좌표(nm)에 놓인 컨택홀, 겹침 영역의 쌍'],
      note: '이미지 위치의 오차와 겹침 영역의 어긋남은 약 15배 크게 그렸습니다.',
      dir: 'overlap', ph: 'ties', emph: 'nominal', view: 'nominal', place: 'nominal',
      beats: [
        { t: '픽셀 좌표에 픽셀 크기를 곱해 nm로 바꾸고, 이미지마다 기록된 위치를 더합니다. 그러면 모든 컨택홀이 ==하나의 마스크 좌표== 위에 놓입니다.',
          at: 'nomE', ph: 'drop', emph: 'place', view: 'place', pic: 'frames' },
        { t: '이웃한 이미지가 겹치는 띠가 **겹침 영역**입니다. 이 띠 안의 컨택홀은 양쪽 이미지에 한 번씩, ==모두 두 번 찍혔습니다==.',
          at: 'nomE', ph: 'strips' },
        { t: '컨택홀 A도 이미지 6과 이미지 11에 모두 찍혔습니다. 같은 컨택홀이므로 한자리에 겹쳐야 하지만, 두 이미지가 본 A는 ' + NUM.gap + ' nm 떨어져 있습니다.',
          at: 'pairA2', ph: 'gap', view: 'ovZoom', data: 'gapA', look: [['이미지 6', 'nom6', 'n'], ['이미지 11', 'nom10', 'n']] },
        { t: '같은 띠의 다른 컨택홀들도 같은 방향으로 같은 만큼 벌어져 있습니다. 컨택홀이 아니라 ==이미지를 놓은 위치가 틀린 것==이며, 벌어진 만큼이 두 이미지의 상대 위치 오차입니다.',
          at: 'pairA2', ph: 'gapAll', view: 'ovStrip' },
        { t: '겹침 영역마다 이런 쌍을 모두 찾아 선으로 이었습니다. 두 이미지의 점이 ==서로에게 가장 가까울 때만== 같은 컨택홀로 봅니다.',
          at: 'nomE', ph: 'ties', deep: 'slip' }
      ],
      terms: [['겹침 영역', '이웃한 두 이미지에 함께 찍힌 띠 모양의 영역.']],
      more: [
        '좌표 변환은 x = (x픽셀 − 이미지 중심) × 픽셀 크기, y = −(y픽셀 − 이미지 중심) × 픽셀 크기입니다. 픽셀 좌표는 y가 아래로, 마스크 좌표는 y가 위로 커지므로 y의 부호를 뒤집습니다. 이미지와 설계의 방향은 같아서(뒤집힘이나 회전 없음), 이렇게 구한 좌표가 곧 그 이미지의 OASIS 파일 좌표입니다.',
        '짝을 찾는 거리에는 상한이 있습니다. 기본값은 연구용 앱 25 nm, MaskReg 100 nm(max_match_nm)입니다.',
        '겹침 영역은 좁아서 컨택홀이 몇 개밖에 들어가지 않습니다. 가장자리에 걸린 컨택홀을 빼면 한 줄만 남기도 합니다.',
        '이 단계에는 RANSAC을 쓰지 않습니다. 겹침 영역 하나에 들어 있는 쌍이 너무 적어 무작위 표본이 의미가 없기 때문입니다. 잘못된 쌍은 지우지 않고 스티칭 뒤의 잔차로 표시합니다.'
      ],
      src: ['spec'] },

    { id: 'stitch', short: '스티칭', group: G[2], name: '겹침 영역의 쌍이 모두 맞도록 이미지를 한꺼번에 옮깁니다',
      brief: '쌍이 벌어진 정도를 모든 겹침 영역에서 모아, 이미지마다 얼마나 옮기면 전체가 가장 잘 맞는지 계산합니다. 이 계산이 스티칭이며, 기본 설정은 이미지마다 평행 이동 하나만 구합니다.',
      io: ['겹침 영역의 쌍', '이미지마다의 이동량, 하나로 이어진 SEM 좌표'],
      note: '이미지를 옮긴 양은 약 15배, 이동량 화살표는 약 110배 크게 그렸습니다.',
      dir: 'stitch', ph: 'joined', emph: 'stitched', view: 'stitched', place: 'stitched',
      beats: [
        { t: '파노라마 사진은 겹친 부분의 같은 물체가 포개지도록 사진을 밀어 맞춰서 만듭니다. **스티칭**(stitching)도 같은 방식으로, ==겹침 영역의 쌍이 포개지도록== 이미지를 옮깁니다.',
          at: 'stE', ph: 'before' },
        { t: '이미지 하나를 한쪽 이웃에 맞추면 반대쪽 이웃과 다시 어긋납니다. 그래서 한 쌍씩 맞추지 않고, ==모든 쌍이 벌어진 거리를 한꺼번에 가장 작게 만드는 이동량==을 계산합니다(**최소제곱법**).',
          at: 'stE', ph: 'before', pic: 'springs' },
        { t: '계산한 만큼 이미지를 옮겼습니다. 화살표가 이미지마다의 이동량이며, 방향과 크기가 제각각입니다.',
          at: 'stE', ph: 'solve', deep: 'models' },
        { t: '벌어져 있던 쌍들이 한 점으로 모였습니다. 두 이미지가 본 A 사이의 거리는 ' + NUM.gap + ' nm에서 ' + NUM.gap3 + ' nm로 줄었습니다. 측정에는 잡음이 있어서 ==모든 쌍을 동시에 0으로 만드는 이동량은 없습니다==.',
          at: 'pairA3', ph: 'joined', view: 'stZoom', data: 'gapA3' },
        { t: '겹침 영역은 이미지끼리의 상대 위치만 알려 줍니다. 모든 이미지를 똑같이 밀어도 겹침은 그대로이므로, ==전체가 통째로 밀린 양은 스티칭으로 정할 수 없습니다==. 이 값은 뒤에서 설계와 맞출 때 정해집니다.',
          at: 'stE', ph: 'gauge' },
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
        '어느 겹침 영역을 쓸지 정하는 방법(stitch_method)은 네 가지입니다. 모든 겹침을 쓰는 방법(기본), 찍은 순서대로 이웃한 이미지끼리만 잇는 방법, 이미지를 한 장씩 놓는 방법, 그리고 반복 패턴에서 한 칸 밀린 쌍을 잔차로 가려내는 방법(기본값: 끔)입니다.',
        '설계 쪽 OASIS 파일도 같은 방법으로 평행 이동만 구해 이어 붙입니다. 이웃한 파일의 설계가 겹침 영역에서 정확히 일치하지 않기 때문입니다.',
        'MaskReg의 Stitching 탭은 이미지의 테두리, 사용한 겹침, 짝을 찾지 못한 겹침, 스티칭되지 않은 이미지를 구분해 보여 줍니다.'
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
        { t: '파일 안에서 컨택홀 하나는 여러 조각의 도형으로 나뉘어 있습니다. 조각을 하나로 합친 모양의 무게중심을 ==그 컨택홀의 설계 위치==로 씁니다. SEM 이미지에서 윤곽선의 무게중심을 쓴 것과 같은 기준입니다.',
          at: 'desA', view: 'desZoom', ph: 'fracture' },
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
        '톤은 이미지마다 판정합니다. 정상 톤으로 읽었을 때 SEM 컨택홀의 50% 이상이 설계와 짝지어지면 정상 톤, 그렇지 않고 반전 톤으로 읽었을 때 50% 이상이면 반전 톤으로 봅니다. 둘 다 아니면 그 이미지는 측정에서 빼고 표시해 둡니다.',
        '측정 영역 전체를 담은 큰 파일 하나가 아니라 이미지마다 작은 파일을 읽으므로, 처리 시간은 파일 크기보다 파일 수에 좌우됩니다.'
      ],
      src: ['spec', 'klayout'] },

    { id: 'match', short: '설계와 비교', group: G[3], name: '컨택홀마다 측정한 위치와 설계 위치의 차이를 구합니다',
      brief: '이어 붙인 SEM 좌표를 설계 위에 겹쳐 놓고 컨택홀끼리 짝을 짓습니다. 짝마다 구한 차이에는 패턴의 오차와 측정 오차가 함께 들어 있어서, 아직 결과로 쓸 수 없습니다.',
      io: ['하나로 이어진 SEM 좌표, 설계 위치', '컨택홀마다의 차이 (SEM − 설계)'],
      note: '차이를 나타내는 화살표는 약 100배 길게 그렸습니다.',
      dir: 'match', ph: 'arrows', emph: 'pairs', view: 'pairs', place: 'pairs',
      beats: [
        { t: '이어 붙인 SEM 좌표(초록 점)를 설계 위치(파란 도형) 위에 겹쳐 놓았습니다. SEM에서 찾은 컨택홀마다 ==가장 가까운 설계 컨택홀이 그 짝==입니다.',
          at: 'parE', ph: 'pair' },
        { t: 'A처럼 두 이미지에 찍힌 컨택홀은 측정값이 둘입니다. 같은 컨택홀의 측정값은 평균해서 하나로 합칩니다.',
          at: 'parA', view: 'parZoom', ph: 'merge' },
        { t: '짝마다 SEM 위치에서 설계 위치를 뺀 값을 화살표로 그렸습니다. A는 ' + NUM.aRaw + ' nm, B는 ' + NUM.bRaw + ' nm입니다.',
          at: 'parE', ph: 'arrows', data: 'rawAB' },
        { t: '화살표들은 제각각이 아닙니다. 이웃끼리 방향과 길이가 비슷하고 영역을 따라 서서히 바뀝니다. 스테이지와 SEM의 배율·회전 오차, 촬영 중의 드리프트가 ==좌표 전체를 함께 밀고 늘렸기 때문==입니다.',
          at: 'parE', ph: 'flow' },
        { t: '따라서 이 차이는 아직 패턴의 오차가 아닙니다. 차이에서 **측정 오차**를 덜어 내야 레지스트레이션 오차가 남으며, 남은 두 단계가 그 일을 합니다.',
          at: 'parE', ph: 'flow', pic: 'layers' }
      ],
      terms: [
        ['SEM − 설계', '측정한 위치에서 설계 위치를 뺀 값. 이 투어에서 ‘차이’는 이 값을 뜻합니다.'],
        ['측정 오차', '패턴이 아니라 측정 과정(스테이지, SEM, 시간에 따른 변화)에서 생긴 오차.']
      ],
      more: [
        '이미지 한 장이 설계에서 통째로 수십 nm 밀려 있을 수 있습니다. 그래서 짝을 짓기 전에 이미지마다 공통 이동량을 먼저 찾습니다. SEM 컨택홀과 설계 컨택홀의 가능한 조합에서 나온 차이를 모아 가장 많이 나타나는 이동량을 고르고, 그만큼 옮긴 상태에서 서로 가장 가까운 것끼리 짝짓습니다. 이 이동량은 짝을 고르는 데만 쓰고 차이를 계산할 때는 쓰지 않습니다.',
        'MaskReg는 스티칭한 위치에서 이미지를 한 장씩 짝짓습니다. 이미 짝지은 이웃 이미지가 있으면 그 이웃들의 차이를 출발점으로 삼습니다.',
        '여러 이미지에 찍힌 컨택홀을 합칠 때는 설계 위치가 5 nm 안에 있는 측정값을 같은 컨택홀로 봅니다. SEM 위치는 기준으로 쓰지 않습니다. 재려는 오차가 들어 있는 값이기 때문입니다.'
      ],
      src: ['spec'] },

    // ---------- 측정 오차 보정 ----------
    { id: 'drift', short: '드리프트 보정', group: G[4], name: '촬영하는 동안 생긴 드리프트를 스트라이프마다 덜어 냅니다',
      brief: '측정에는 시간이 걸리고, 그동안 SEM이 보는 위치는 조금씩 흘러갑니다. 스트라이프마다 찍은 시각이 다르므로 이 변화를 스트라이프별로 구해 뺍니다. 아핀 변환보다 먼저 해야 하는 단계입니다.',
      io: ['컨택홀마다의 차이 (SEM − 설계)', '드리프트를 뺀 차이'],
      note: '세 벽은 스트라이프마다 x 방향 차이의 행 평균을 높이로 나타낸 것이고, 모양과 크기는 예입니다. 이 단계는 연구용 앱과 노트북의 흐름이며, MaskReg는 이동 창 아핀으로 대신합니다.',
      dir: 'drift', ph: 'rows', emph: 'drift', view: 'drift', place: 'drift',
      beats: [
        { t: '많은 이미지를 찍는 동안 SEM이 보는 위치는 조금씩 흘러갑니다. 이 현상이 **드리프트**(drift)입니다. 스트라이프 안에서는 한 방향으로 차례로 찍으므로, ==y 위치가 곧 찍은 순서==입니다.',
          at: 'drE', ph: 'time', view: 'driftTop', data: 'order6' },
        { t: '같은 높이(y)의 컨택홀은 거의 같은 때 찍혔습니다. 이 컨택홀들의 차이를 평균하면 패턴마다 다른 오차는 상쇄되고 ==그 시점에 측정이 밀려 있던 양==이 남습니다. 이 값이 **행 평균**입니다.',
          at: 'drE', ph: 'rows' },
        { t: '스트라이프마다 행 평균을 y를 따라 세운 것이 이 세 벽입니다. 측정 오차가 배율과 회전뿐이라면 윗변이 직선이어야 하는데, 스트라이프마다 다르게 휘어 있습니다. ==휜 부분이 드리프트==이며, 아핀 변환으로는 없앨 수 없습니다.',
          at: 'fence2', ph: 'bend', look: [['스트라이프 1', 'fenceS0', 'n'], ['스트라이프 2', 'fenceS1', 'n'], ['스트라이프 3', 'fenceS2', 'n']] },
        { t: '스트라이프마다 윗변을 매끄러운 곡선으로 맞추고, 세 스트라이프에 공통인 직선(점선)과의 차이를 그 스트라이프의 좌표에서 뺍니다. 윗변이 직선으로 펴집니다.',
          at: 'fence2', ph: 'subtract', pic: 'bendMinusLine' },
        { t: '직선 성분은 다음 단계의 아핀 변환에 넘깁니다. 이 보정의 한계는, 패턴의 실제 오차가 y를 따라 천천히 변한다면 드리프트와 구별되지 않아 함께 빠진다는 점입니다.',
          at: 'drE', ph: 'done' }
      ],
      terms: [
        ['드리프트', '측정하는 동안 장비가 보는 위치가 시간에 따라 조금씩 변하는 현상.'],
        ['행 평균', '같은 y에 있는 컨택홀들의 차이를 평균한 값. y를 따라 늘어놓으면 변화의 모양이 보입니다.']
      ],
      more: [
        '이 예에서 드리프트를 빼지 않고 아핀 변환만 맞추면, 측정 오차가 ' + f1(SKIP.rms) + ' nm(RMS) 남고 정상적인 컨택홀 ' + SKIP.out + '개가 허용 범위 0.5 nm를 벗어납니다. 드리프트를 먼저 빼면 ' + f1(REMAIN[3]) + ' nm가 남습니다.',
        '실제 계산 순서는 다음과 같습니다. 먼저 찍은 순서대로 이웃한 이미지끼리만 이어 붙입니다(같은 스트라이프 안의 이웃, 그리고 스트라이프가 바뀌는 자리의 두 이미지). 서로 다른 스트라이프의 쌍에는 두 스트라이프의 드리프트가 섞여 있기 때문입니다. 이 좌표에서 스트라이프별 곡선과 공통 직선을 구해 휜 부분을 빼고, 그 뒤에 모든 겹침 영역으로 다시 스티칭합니다.',
        '곡선은 행마다 그 주변(창의 절반 거리 안)의 행 평균에 직선을 맞춰 구하는 국소 맞춤입니다. 창의 기본값은 노트북에서 40 µm입니다. x 방향과 y 방향 차이를 각각 보정합니다.',
        '아핀 변환을 먼저 맞추지 않는 이유는, 보정 전의 데이터에 맞춘 아핀 변환이 패턴의 실제 오차 일부를 가져갈 수 있기 때문입니다. 전체에 대한 아핀 변환은 마지막의 RANSAC 한 번뿐입니다.',
        '알려진 문제: 짝을 찾지 못한 이미지가 찍은 순서의 사슬을 끊으면 가장 긴 조각만 이어지고, 나머지 이미지는 기록된 위치에 남습니다(docs/OPEN.md).'
      ],
      src: ['spec', 'open'] },

    { id: 'ransac', short: '아핀 보정', group: G[4], name: '좌표 전체에 걸친 측정 오차를 아핀 변환 하나로 구합니다',
      brief: '배율, 회전, 직교도의 오차와 전체의 평행 이동은 좌표 전체를 한 가지 규칙으로 틀어 놓습니다. 이 규칙을 아핀 변환 하나로 구하되, 크게 벗어난 패턴에 끌려가지 않도록 RANSAC을 씁니다.',
      io: ['드리프트를 뺀 차이', '아핀 변환 G, 인라이어와 아웃라이어'],
      note: '점이 설계 위치에서 벗어난 거리는 약 200배 크게 그렸고, 파란 원의 반지름이 0.5 nm입니다. 표본과 개수는 예입니다. 이 단계는 연구용 앱과 노트북의 흐름입니다.',
      dir: 'ransac', ph: 'raw', emph: 'ransac', view: 'ransac', place: 'ransac',
      beats: [
        { t: 'SEM의 배율이 조금 틀리면 측정 좌표 전체가 늘어나고, 이미지가 조금 돌아가 있으면 전체가 회전합니다. 평행 이동, 배율, 회전, 직교도 오차를 하나로 묶은 것이 **아핀 변환**(affine transform)입니다.',
          at: 'raE', ph: 'raw', pic: 'affineTerms' },
        { t: '측정 좌표를 투명 필름에 찍어 설계 위에 올려놓았다고 생각하면 됩니다. 필름을 밀고, 돌리고, 늘려서 전체가 가장 잘 겹치게 하고도 ==남는 어긋남이 패턴의 오차==입니다.',
          at: 'raE', ph: 'film' },
        { t: '문제는 맞추는 방법입니다. 모든 컨택홀을 똑같이 믿고 한 번에 맞추면, 크게 벗어난 컨택홀이 변환을 자기 쪽으로 끌어당깁니다.',
          at: 'raE', ph: 'far', pic: 'pull', look: [['B', 'raB', 'e']] },
        { t: '**RANSAC**은 순서를 바꿉니다. 컨택홀 세 개를 무작위로 고르고, 그 셋을 설계 위치에 정확히 올려놓는 아핀 변환을 만듭니다. ==세 쌍이면 아핀 변환 하나가 정해집니다==.',
          at: 'tri', ph: 'sample' },
        { t: '그 변환을 모든 컨택홀에 적용한 뒤, 설계 위치에서 0.5 nm 안에 들어온 컨택홀을 셉니다. 원 안에 들어온 초록 점 ' + NUM.counts[0] + '개가 ==이 변환에 동의한 컨택홀==입니다.',
          at: 'raE', ph: 'apply', data: 'iter' },
        { t: '두 번째 표본에는 B가 들어 있습니다. B에 맞춘 변환은 나머지 컨택홀을 설계 위치에서 멀어지게 하므로, 동의한 컨택홀은 ' + NUM.counts[1] + '개뿐입니다. ==크게 벗어난 컨택홀은 동의를 얻지 못합니다==.',
          at: 'raE', ph: 'applyB', data: 'iter', look: [['B', 'raB', 'e']] },
        { t: '표본을 바꿔 가며 같은 일을 되풀이하고, 동의를 가장 많이 얻은 변환을 고릅니다. 이 예에서는 네 번째 표본이 ' + NUM.counts[3] + '개의 동의를 얻었습니다.',
          at: 'raE', ph: 'iterate', data: 'iter', deep: 'iters' },
        { t: '고른 변환에 동의한 컨택홀이 **인라이어**, 나머지가 **아웃라이어**입니다. 인라이어 전체로 변환을 다시 맞춘 것이 최종 아핀 변환 G이며, G는 ==아웃라이어를 포함한 모든 컨택홀==에 적용합니다.',
          at: 'raE', ph: 'refit', data: 'outl', deep: 'window' }
      ],
      terms: [
        ['아핀 변환', '평행 이동, 배율, 회전, 기울어짐(직교도)을 합친 좌표 변환. 직선은 직선으로, 평행선은 평행선으로 옮깁니다.'],
        ['RANSAC', '무작위로 고른 최소한의 표본으로 변환을 만들고, 가장 많은 데이터가 동의하는 변환을 고르는 방법(random sample consensus).'],
        ['인라이어', '고른 변환을 적용했을 때 허용 범위(이 저장소는 0.5 nm) 안에 들어오는 컨택홀. 변환을 맞추는 데 씁니다.'],
        ['아웃라이어', '허용 범위 밖에 남는 컨택홀. 변환을 맞출 때만 빠지고, 결과에는 그대로 남습니다.']
      ],
      more: [
        '허용 범위 τ는 0.5 nm로 고정되어 있습니다. 동의한 수가 같으면 인라이어의 잔차 합이 작은 쪽을 고릅니다. 마지막 맞춤은 인라이어가 더 바뀌지 않을 때까지 최대 3번 반복합니다.',
        '인라이어는 제대로 만들어진 패턴이라고 가정합니다. 그래서 인라이어에 맞춘 G는 측정 오차만 나타내고, G를 모든 컨택홀에 적용하면 아웃라이어의 오차가 그대로 드러납니다.',
        '크게 벗어난 값이 몇 개뿐일 때는 한 번에 맞춰도 변환이 조금밖에 끌려가지 않습니다. RANSAC이 필요한 것은 잘못 찾은 컨택홀이나 잘못 지은 짝처럼 크게 틀린 값이 한쪽에 몰려 있을 수 있기 때문입니다.',
        'RANSAC은 SEM 좌표를 설계에 맞추는 이 단계에서만 쓰고, 스티칭에는 쓰지 않습니다. 연구용 앱의 RANSAC 모니터 탭에서 표본이 바뀌는 과정을 볼 수 있습니다.',
        '아핀 변환은 설계 위치들의 중심을 기준점으로 삼아 적용합니다. 멀리 떨어진 원점을 기준으로 하면 회전과 배율이 평행 이동과 뒤섞이기 때문입니다.'
      ],
      src: ['spec', 'ransac81'] },

    // ---------- 결과 ----------
    { id: 'report', short: '결과', group: G[5], name: 'G를 적용하고 남은 차이가 레지스트레이션 오차입니다',
      brief: '측정 오차를 덜어 내고 남은 값을 컨택홀마다 보고합니다. 화살표 지도, 색 지도, 행·열 평균, 통계는 같은 값을 서로 다른 범위에서 보여 줍니다.',
      io: ['G를 적용한 SEM 좌표, 설계 위치', '컨택홀마다의 레지스트레이션 오차, 지도와 통계'],
      note: '오차 화살표는 약 400배 길게 그렸습니다. 값은 예입니다.',
      dir: 'report', ph: 'arrows', emph: 'report', view: 'report', place: 'report',
      beats: [
        { t: 'G를 적용한 SEM 위치에서 설계 위치를 뺀 값이 컨택홀마다의 레지스트레이션 오차입니다. 좌표 전체에 걸쳐 있던 흐름은 사라지고, ==패턴마다 제각각인 작은 오차==가 남았습니다.',
          at: 'reE', ph: 'arrows' },
        { t: 'A의 오차는 ' + vec(RES[IA], f2) + ' nm로, 예제를 만들 때 A에 넣어 둔 ' + vec(A_TRUE, f2) + ' nm와 거의 같습니다. B도 넣어 둔 값 그대로 드러났습니다. ==측정 오차를 덜어 내자 처음에 넣어 둔 값이 돌아온 것==입니다.',
          at: 'reA', ph: 'truth', view: 'reAB', data: 'errAB' },
        { t: '오차의 x 성분(dx)을 색으로 나타내면 지도가 됩니다. 어느 영역이 어느 쪽으로 밀렸는지, 유난히 큰 값이 어디에 있는지 한눈에 보입니다. y 성분(dy)도 같은 방식으로 그립니다.',
          at: 'reE', ph: 'heat' },
        { t: '지도 옆에는 행마다의 평균을, 아래에는 열마다의 평균을 둡니다. 컨택홀 하나하나의 값에 묻혀 있던 ==위치에 따른 경향==이 평균에서 드러납니다.',
          at: 'rowWall', ph: 'profiles', view: 'reWalls', look: [['행 평균', 'rowWall', 'n'], ['열 평균', 'colWall', 's']] },
        { t: '전체를 요약하는 값은 성분마다의 평균, 3σ, 최댓값입니다. 3σ는 표준편차의 세 배로, 마스크의 위치 정밀도를 나타낼 때 흔히 쓰는 값입니다.',
          at: 'reE', ph: 'heat', data: 'stats', deep: 'views' },
        { t: 'G도 결과의 일부입니다. 평행 이동, 배율, 회전, 직교도로 풀어 쓰면 측정 좌표가 얼마나 틀어져 있었는지 알 수 있습니다. 다만 마스크 전체가 고르게 늘어나거나 돌아간 오차는 측정 오차와 구별할 수 없어 G에 함께 들어갑니다.',
          at: 'reE', ph: 'heat', pic: 'gTerms' }
      ],
      terms: [
        ['dx, dy', '오차의 x 성분과 y 성분(nm).'],
        ['3σ', '표준편차의 세 배.']
      ],
      more: [
        '오차는 인라이어와 아웃라이어를 가리지 않고 모든 컨택홀에 대해 계산합니다. 부호는 SEM − 설계입니다.',
        'G의 성분은 평행 이동(nm), 배율(ppm), 회전과 직교도(도)로 표시하며, 성분마다 그 성분만으로 가장 먼 컨택홀이 얼마나 움직이는지도 함께 적습니다.',
        'MaskReg는 결과를 데이터 폴더의 MaskReg_analysis.npz에 저장합니다. 폴더를 다시 열면 새로 계산하지 않고 저장된 결과를 보여 주며, 새로 실행하면 이전 결과는 MaskReg_backups 폴더로 옮겨 둡니다.',
        '다른 장비로 측정한 같은 마스크의 결과(X, Y, dX, dY 네 열의 텍스트 파일)를 불러와 지도와 행 평균에 겹쳐 비교할 수 있습니다.'
      ],
      src: ['spec'] },

    // ---------- 정리 ----------
    { id: 'recap', short: '전체 흐름', group: G[6], name: '측정이 보탠 오차를 차례로 덜어 내면 패턴의 오차가 남습니다',
      brief: '과정 전체는 두 부분입니다. 앞부분은 나눠 찍은 이미지를 하나의 좌표로 만들고, 뒷부분은 그 좌표에서 측정 오차를 덜어 내 패턴의 오차만 남깁니다.',
      io: null,
      note: '3D 모델의 값은 모두 설명을 위해 만든 예입니다.',
      dir: 'recap', ph: 'flow', emph: 'all', view: 'all', place: null,
      beats: [
        { t: 'SEM이 측정 영역을 겹치게 나눠 찍고, 이미지마다 컨택홀의 중심을 ==픽셀보다 정밀하게== 찾았습니다.',
          at: 'tilesE', view: 'recapLow', emph: 'recapLow', ph: 'low' },
        { t: '기록된 위치에 놓은 이미지는 겹침 영역에서 어긋나 있었고, 스티칭이 ==모든 쌍을 한꺼번에 맞춰== 하나의 좌표로 이었습니다.',
          at: 'stE', view: 'recapMid', emph: 'recapMid', ph: 'mid' },
        { t: '설계 위치와 짝지어 컨택홀마다 차이를 구하고, ==스트라이프마다 드리프트를 뺐습니다==.',
          at: 'drE', view: 'recapHigh', emph: 'recapHigh', ph: 'high' },
        { t: 'RANSAC으로 구한 아핀 변환 G가 좌표 전체에 걸친 측정 오차를 없앴고, ==남은 차이가 레지스트레이션 오차==가 되었습니다.',
          at: 'reE', view: 'recapTop', emph: 'recapTop', ph: 'top' },
        { t: '측정이 보탠 오차는 단계마다 줄었습니다. 이미지를 기록된 위치에 놓았을 때 ' + f1(REMAIN[0]) + ' nm였던 것이, 스티칭과 드리프트 보정, 아핀 보정을 거쳐 ' + f1(REMAIN[3]) + ' nm가 되었습니다.',
          at: 'towerE', ph: 'lanes', emph: 'flowA', pic: 'peel' }
      ],
      terms: [],
      more: [
        '각 단계는 사양서의 S1–S8에 대응합니다. 설계 읽기(S1), 컨택홀 찾기(S2), 기록된 위치에 놓기(S3), 겹침 영역의 쌍 찾기(S4), 스티칭(S5), 설계와 짝짓기(S6), RANSAC 아핀(S7), 오차 보고(S8)이며, 드리프트 보정은 S8에 설명된 연구용 흐름의 단계입니다.',
        '마지막 그림의 값은 예제에 넣어 둔 실제 오차를 알기 때문에 계산할 수 있습니다. 실제 데이터에서는 패턴의 오차와 측정 오차가 따로 주어지지 않습니다.',
        '이 투어의 예제는 설명을 위해 만든 값으로 계산한 것이며, 실제 데이터에서의 정확도나 처리 시간을 보여 주지 않습니다.'
      ],
      src: ['spec'] }
  ];
