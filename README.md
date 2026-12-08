# SoccerWageAnalyze

> 유럽 5대 리그 필드 플레이어 4,006명(2023/24~2025/26)의 데이터를 바탕으로 연봉이 무엇으로 정해지는지 분석한 프로젝트입니다. 경기 스탯, Transfermarkt 정보, 연봉 데이터를 이름 기반 퍼지 매칭으로 연결했습니다.

분석해 보니 연봉은 경기 스탯보다 소속 구단의 시장가치와 나이로 대부분 설명됐습니다. 다만 같은 선수가 구단을 옮기기 전후를 비교하면, 구단 효과의 절반 정도는 실력 좋은 선수가 큰 구단으로 옮겨 가는 선택 효과였습니다. 단계별 근거와 수치는 [`docs/ANALYSIS.md`](docs/ANALYSIS.md)에 정리했습니다.

---

## Project Background & Contribution

본 프로젝트는 초기 2인 팀 프로젝트로 진행되었던 축구 선수 연봉 데이터 분석을 바탕으로 합니다.
이후 기존 분석을 단순히 확장하는 대신, 데이터 전처리부터 분석 방향 설정, 분석 수행 및 결과 도출까지 전반적인 과정을 개인적으로 재수행하였습니다.

### Project History

- Initial Project: 2인 팀으로 초기 데이터 분석 수행
- Independent Re-analysis: 기존 프로젝트를 바탕으로 데이터 전처리 및 분석 과정 전반을 독립적으로 재수행
- Current Repository: 개인 재분석 결과 및 추가 분석 내용 관리

### Contributors

- Initial Project: SeomunSol, [ssoyeonii](https://github.com/ssoyeonii)
- Current Analysis & Repository Maintenance: SeomunSol

---

## 주요 기능 (Key Features)

- ID 없는 3개 데이터 통합
  - 공통 ID가 없는 연봉, Transfermarkt, FBref 데이터를 RapidFuzz 이름 유사도로 연결합니다.
  - 같은 시즌·같은 팀 후보 안에서 먼저 찾고, 실패하면 같은 국적 후보 안에서 한 번 더 찾습니다.
  - 데이터마다 나이 표기가 달라 반올림 나이와 내림 나이를 둘 다 비교합니다.
- 시차 매칭
  - t 시즌 연봉에 t-1 시즌 스탯을 붙입니다.
  - 후보는 이름 0.55, 출생연도 0.20, 국적 0.15, 팀 0.10 가중치의 신뢰도 점수로 고릅니다. 이적생은 팀 가중치를 절반으로 줄입니다.
  - 82점 이상인 매칭만 확정으로 씁니다. 시즌별 매칭률은 약 76%입니다.
- 전처리
  - 출전 450분 이하 선수와 골키퍼는 제외합니다.
  - 결측 비율 30% 이상인 칼럼은 삭제하고, 나머지 결측은 포지션별 중앙값으로 채웁니다.
  - 연봉은 log1p로 변환합니다.
- 포지션별 변수 선택
  - 상관 히트맵을 확인한 뒤 연봉과 상관이 약한 변수(|r| < 0.05)를 지웁니다.
  - 서로 상관이 0.85를 넘는 변수 쌍은 하나만 남깁니다.
  - VIF가 10을 넘는 변수는 반복해서 제거합니다. 178개였던 변수가 78개가 됩니다.
- 모델링과 해석
  - 포지션(FW/MF/DF)별로 OLS, Random Forest, XGBoost를 학습합니다.
  - 같은 선수가 학습·평가 데이터에 동시에 들어가지 않도록 선수 단위로 데이터를 나눕니다(GroupKFold).
  - SHAP, PDP, 가설별 회귀로 결과를 해석합니다.
- 후속 분석
  - 구단가치를 빼거나 통제한 모델과 비교합니다.
  - 이강인·김민재 케이스 스터디와 경기력 대비 저평가 선수 랭킹을 만듭니다.
  - 이적생 분석은 1차 차분 회귀와 시즌 중 이적 비교로 합니다.

주요 결과 (데이터 출처: FBref(Sports Reference), Capology, Transfermarkt)

| 항목 | FW | MF | DF |
|---|---|---|---|
| XGBoost 테스트 R² | 0.571 | 0.635 | 0.693 |
| 구단가치+나이+출전시간 3변수 모델의 설명력 비율 | 84% | 94% | 89% |
| 3변수 통제 후 스탯으로 잔차 예측 (CV R²) | 0.014 | -0.030 | 0.039 |

| 이적 유형 | n | 다음 시즌 연봉 배율 |
|---|---|---|
| 상향 이적 | 198 | x2.36 |
| 잔류 | 1,440 | x1.24 |
| 하향 이적 | 200 | x1.09 |

구단가치 탄력성은 선수 간 비교에서 0.87, 같은 선수의 이적 전후 비교에서 0.44였습니다.

---

## Data Sources

본 프로젝트는 Kaggle 데이터셋 2종과 직접 웹 스크래핑한 FBref 연봉 데이터를 활용했습니다.

### 1. Kaggle Dataset: Transfermarkt

- Dataset: player-scores
- Author: davidcariboo
- Source: https://www.kaggle.com/datasets/davidcariboo/player-scores
- Version: 별도 기록 없음
- Accessed: 2026-06-15
- Method: Google Colab에서 Kaggle API로 다운로드
- Used For: 선수·구단 시장가치, 생년월일, 출전시간 (2023/24~2025/26). 가공한 파일명은 `transfermarkt_big5_player_season_23_26.csv`

### 2. Kaggle Dataset: FBref 선수 스탯

- Dataset: top-5-league-football-player-stats-2017-2025
- Author: emrey3lmaz
- Source: https://www.kaggle.com/datasets/emrey3lmaz/top-5-league-football-player-stats-2017-2025
- Version: 별도 기록 없음
- Accessed: 2026-06-15
- Method: Google Colab에서 Kaggle API로 다운로드해 CSV로 저장
- Used For: 선수별 경기 스탯 (2022/23~2024/25, 연봉 시즌의 직전 시즌)

### 3. Web Scraped Data: FBref 연봉

- Source Website: FBref (Sports Reference). 연봉 수치는 FBref 페이지에 Capology 제공으로 표시된 추정치
- Collection Date: 2026-06-15
- Method: Python 기반 웹 스크래핑 후 시즌·리그별 Google Sheets로 정리
- Collected Fields: 선수명, 국적, 포지션, 소속팀, 나이, 주급, 연봉, 구단 연봉
- Used For: 2023/24~2025/26 선수 연봉 분석. 2022/23은 전 시즌 대비 연봉 변화 계산에 사용. 구단 연봉은 현재 분석 코드에서 사용하지 않음

수집 페이지:

| 리그 | 2022-2023 | 2023-2024 | 2024-2025 | 2025-2026 |
|---|---|---|---|---|
| Premier League | [링크](https://fbref.com/en/comps/9/2022-2023/wages/2022-2023-Premier-League-Wages) | [링크](https://fbref.com/en/comps/9/2023-2024/wages/2023-2024-Premier-League-Wages) | [링크](https://fbref.com/en/comps/9/2024-2025/wages/2024-2025-Premier-League-Wages) | [링크](https://fbref.com/en/comps/9/2025-2026/wages/2025-2026-Premier-League-Wages) |
| La Liga | [링크](https://fbref.com/en/comps/12/2022-2023/wages/2022-2023-La-Liga-Wages) | [링크](https://fbref.com/en/comps/12/2023-2024/wages/2023-2024-La-Liga-Wages) | [링크](https://fbref.com/en/comps/12/2024-2025/wages/2024-2025-La-Liga-Wages) | [링크](https://fbref.com/en/comps/12/2025-2026/wages/2025-2026-La-Liga-Wages) |
| Serie A | [링크](https://fbref.com/en/comps/11/2022-2023/wages/2022-2023-Serie-A-M-Wages) | [링크](https://fbref.com/en/comps/11/2023-2024/wages/2023-2024-Serie-A-M-Wages) | [링크](https://fbref.com/en/comps/11/2024-2025/wages/2024-2025-Serie-A-M-Wages) | [링크](https://fbref.com/en/comps/11/2025-2026/wages/2025-2026-Serie-A-M-Wages) |
| Bundesliga | [링크](https://fbref.com/en/comps/20/2022-2023/wages/2022-2023-Bundesliga-Wages) | [링크](https://fbref.com/en/comps/20/2023-2024/wages/2023-2024-Bundesliga-Wages) | [링크](https://fbref.com/en/comps/20/2024-2025/wages/2024-2025-Bundesliga-Wages) | [링크](https://fbref.com/en/comps/20/2025-2026/wages/2025-2026-Bundesliga-Wages) |
| Ligue 1 | [링크](https://fbref.com/en/comps/13/2022-2023/wages/2022-2023-Ligue-1-Wages) | [링크](https://fbref.com/en/comps/13/2023-2024/wages/2023-2024-Ligue-1-Wages) | [링크](https://fbref.com/en/comps/13/2024-2025/wages/2024-2025-Ligue-1-Wages) | [링크](https://fbref.com/en/comps/13/2025-2026/wages/2025-2026-Ligue-1-Wages) |

### Data Processing

- 데이터 정제 및 결측치 처리
- 공통 ID가 없는 데이터 간 선수 매칭 (이름 퍼지 매칭)
- 중복 데이터 확인, 연봉 로그 변환으로 이상치 영향 완화
- 분석 목적에 맞는 데이터 통합

---

## 기술 스택 (Tech Stack)

| 구분 | 사용 기술 |
|---|---|
| 언어 | Python 3 |
| 실행 환경 | Google Colab, Google Drive |
| 데이터 처리 | pandas, NumPy |
| 데이터 수집 | Kaggle API, gspread (Google Sheets) |
| 매칭 | RapidFuzz, Unidecode |
| 모델링 | scikit-learn, XGBoost |
| 통계 분석 | statsmodels |
| 해석 | SHAP |
| 시각화 | Matplotlib, Seaborn |

---

## 시작하기 (Getting Started)

### 사전 요구사항 (Prerequisites)

- Python 3.10 이상 (Google Colab 권장)
- Google 계정과 Google Drive
- Kaggle API 토큰 `kaggle.json`
- 연봉 데이터가 담긴 Google Sheets (출처는 [Data Sources](#data-sources) 참고)
- Transfermarkt 데이터 `transfermarkt_big5_player_season_23_26.csv` (출처는 [Data Sources](#data-sources) 참고)

> 데이터 파일과 `kaggle.json`은 저장소에 들어 있지 않습니다. 토큰은 코드에 직접 쓰지 말고 `~/.kaggle/kaggle.json`에 두세요.

### 설치 방법 (Installation)

```bash
git clone https://github.com/SeomunSol/SoccerWageAnalyze.git
cd SoccerWageAnalyze
pip install -r requirements.txt
```

Kaggle 토큰 설정:

```bash
mkdir -p ~/.kaggle
cp /path/to/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 실행 방법 (Usage)

모든 스크립트는 Colab에서 Google Drive를 마운트한 상태로 실행하도록 작성했습니다. 입출력 경로는 `/content/drive/MyDrive/` 기준입니다.

```python
from google.colab import drive
drive.mount('/content/drive')
```

`pipeline/` 안의 파일을 번호 순서대로 실행합니다. 앞 단계에서 저장한 CSV를 다음 단계가 읽어 갑니다.

```bash
python pipeline/01_collect_stats.py        # FBref 스탯 다운로드, 3개 시즌 추출
python pipeline/02_collect_wage.py         # 연봉 시트 통합 → playerwage_final_3_seasons.csv
python pipeline/03_match_wage_tm.py        # 연봉 ↔ Transfermarkt 매칭
python pipeline/04_match_stats_lag.py      # 직전 시즌 스탯 시차 매칭 → wage_tm_stats_FINAL.csv
python pipeline/05_build_master.py         # 칼럼 정리 → FINAL_MASTER3
python pipeline/06_preprocess.py           # 450분 필터, 포지션, 결측, 로그 변환
python pipeline/07_eda_feature_selection.py
python pipeline/08_modeling.py
python pipeline/09_club_value_comparison.py
python pipeline/10_case_study_ranking.py
python pipeline/11_transfer_analysis.py
python pipeline/12_midseason_transfer.py
```

- 03번 결과는 수동 검토를 거쳐 `wage_tm_FINAL_MATCHED_with_manual.csv`로 저장한 뒤 04번에서 사용했습니다.
- Colab 셀에서 실행할 때는 각 파일 내용을 셀에 붙여 넣거나 `%run pipeline/08_modeling.py` 형태로 실행하면 됩니다.
- `reports/`에는 집계 결과만 담았습니다. 선수 이름과 연봉이 함께 나오는 표와 그래프(랭킹, 케이스 스터디, 시즌 중 이적), 선수 개개인의 값이 보이는 산점도는 올리지 않았습니다.

---

## 프로젝트 구조 (Directory Structure)

```
SoccerWageAnalyze/
├── README.md
├── LICENSE                       # MIT 라이선스
├── requirements.txt
├── .gitignore                    # data/, kaggle.json, *.zip 등 제외
├── docs/
│   └── ANALYSIS.md               # 단계별 판단 근거와 수치 상세 정리
├── pipeline/                     # 실제 실행한 분석 코드 (번호 순서대로 실행)
│   ├── 01_collect_stats.py       # Kaggle FBref 스탯 수집
│   ├── 02_collect_wage.py        # 연봉 시트 통합, 전 시즌 대비 변화, 시즌 필터
│   ├── 03_match_wage_tm.py       # 연봉 ↔ Transfermarkt 퍼지 매칭
│   ├── 04_match_stats_lag.py     # 연봉+TM ↔ t-1 시즌 스탯 매칭
│   ├── 05_build_master.py        # 마스터 데이터 칼럼 정리
│   ├── 06_preprocess.py          # 필터링, 포지션 재분류, 결측치, 로그 변환
│   ├── 07_eda_feature_selection.py  # 상관 히트맵, 상관 필터, VIF
│   ├── 08_modeling.py            # OLS/RF/XGB, SHAP, PDP, 가설 검증
│   ├── 09_club_value_comparison.py  # 구단가치 제외·통제 비교 모델
│   ├── 10_case_study_ranking.py  # 이강인·김민재 케이스, 저평가 랭킹
│   ├── 11_transfer_analysis.py   # 이적생 1차 차분 분석
│   └── 12_midseason_transfer.py  # 시즌 중 이적 비교
└── reports/
    ├── figures/                  # SHAP, PDP, 이적 분석 집계 그래프
    └── tables/                   # 모델 성능, 가설 검증, 이적 분석 결과표
```

---

## 라이선스 (License)

이 프로젝트는 MIT 라이선스를 따릅니다. 자세한 내용은 [`LICENSE`](LICENSE) 파일을 참고하세요.

```
MIT License

Copyright (c) 2026 SeomunSol
```

MIT 라이선스는 이 저장소의 코드에만 적용됩니다. 데이터와 데이터에서 만든 표·그래프에는 적용되지 않습니다.

### 데이터 출처 표시 (Attribution)

- 선수·구단 시장가치 등: [Transfermarkt](https://www.transfermarkt.com), Kaggle [player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores) 경유
- 경기 스탯: [FBref](https://fbref.com) (Sports Reference), Kaggle [top-5-league-football-player-stats-2017-2025](https://www.kaggle.com/datasets/emrey3lmaz/top-5-league-football-player-stats-2017-2025) 경유
- 연봉: [FBref](https://fbref.com) 연봉 페이지, 원 제공처 [Capology](https://www.capology.com)

데이터에 대한 권리는 각 원 출처에 있습니다. 이 저장소에는 원본 데이터를 포함하지 않으며, 위 사이트들과 제휴하거나 승인받은 프로젝트가 아닙니다.
