# 01. FBref 경기 스탯 수집 (Kaggle)
# 캐글 데이터셋을 받아 22/23, 23/24, 24/25 3개 시즌만 남긴다.
# 원본은 세미콜론 구분이고 줄바꿈이 꼬인 행이 있어 한 줄씩 읽으면서 칼럼 수가 맞지 않는 행은 건너뛴다.
# 실행 전: kaggle.json 을 ~/.kaggle/ 에 두고 chmod 600 (토큰은 코드에 적지 않는다)
#          from google.colab import drive; drive.mount('/content/drive')

import os
import glob
import csv
import pandas as pd

# =====================================================================
# 1) 캐글 데이터셋 다운로드
# =====================================================================
RAW2 = "kaggle_raw_new"
os.makedirs(RAW2, exist_ok=True)
print("캐글 데이터셋을 다운로드 중입니다...")
os.system(
    f'kaggle datasets download -d emrey3lmaz/top-5-league-football-player-stats-2017-2025 --unzip -p "{RAW2}"'
)

all_csv = glob.glob(RAW2 + "/**/*.csv", recursive=True)
if not all_csv:
    raise FileNotFoundError("CSV 파일을 찾을 수 없습니다.")

csv_file = all_csv[0]
print(f"찾아낸 데이터셋 파일: {os.path.basename(csv_file)}")

# =====================================================================
# 2) 데이터 정밀 스트림 파싱 및 3개 시즌 필터링
# =====================================================================
print("손상된 포맷을 우회하며 세미콜론(;) 기준 정밀 파싱을 시작합니다...")

# 추출 대상 시즌 정의 및 변환 맵
season_mapping = {
    "2223": "22/23",
    "2324": "23/24",
    "2425": "24/25"
}

parsed_rows = []
header = []

# 판다스로 바로 읽지 않고, 텍스트 스트림으로 한 줄씩 열어 검증
with open(csv_file, mode="r", encoding="utf-8", errors="ignore") as f:
    # 세미콜론 구분자 지정
    reader = csv.reader(f, delimiter=';')

    # 첫 줄에서 정확한 컬럼명 리스트 추출
    header = [col.strip() for col in next(reader)]

    # 우리가 가공할 핵심 컬럼들의 정확한 인덱스 위치 파악
    try:
        season_idx = header.index("season")
        player_idx = header.index("player")
        team_idx = header.index("team")
        league_idx = header.index("league")
    except ValueError as e:
        raise KeyError(f"필수 컬럼을 헤더에서 찾을 수 없습니다: {e}")

    expected_column_count = len(header)

    # 본문 데이터 가공 및 필터링
    for row in reader:
        # 줄바꿈 꼬임 등으로 컬럼 개수가 망가진 행은 안전하게 패스
        if len(row) != expected_column_count:
            continue

        current_season = row[season_idx].strip()

        # 타겟 3개 시즌에 포함되는 데이터만 바구니에 담기
        if current_season in season_mapping:
            # 시즌명을 직관적인 포맷('22/23' 등)으로 치환
            row[season_idx] = season_mapping[current_season]
            parsed_rows.append(row)

# =====================================================================
# 3) 데이터프레임 빌드 및 통합 파일 저장
# =====================================================================
if not parsed_rows:
    print("조건에 맞는 데이터가 없거나 모든 행이 유실되었습니다. 파일 구조를 다시 확인하세요.")
else:
    print(f"정제 완료된 정상 행 수: {len(parsed_rows)}개")

    # 깨끗한 데이터로 데이터프레임 생성
    df_clean = pd.DataFrame(parsed_rows, columns=header)

    # 시즌 -> 리그 -> 팀 -> 선수 순으로 깔끔하게 정렬
    df_clean = df_clean.sort_values(by=["season", "league", "team", "player"]).reset_index(drop=True)

    # 4) 범용적인 쉼표(,) 기반 통합 CSV 파일로 저장
    output_file = "/content/drive/MyDrive/top5_players_3_seasons_integrated.csv"
    df_clean.to_csv(output_file, index=False, encoding="utf-8-sig")

    print("\n" + "="*50)
    print(f"통합 저장이 완료되었습니다: {output_file}")
    print(f"최종 데이터 형태 (행, 열): {df_clean.shape}")
    print("="*50)

    # 결과 요약 검증
    print("\n=== [검증] 추출된 파일의 시즌별 데이터 인원수 ===")
    print(df_clean['season'].value_counts())

    print("\n=== [검증] 상위 5개 행 데이터 미리보기 ===")
    print(df_clean[['season', 'league', 'team', 'player']].head())