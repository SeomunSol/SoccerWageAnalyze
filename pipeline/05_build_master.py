# 05. 마스터 데이터 정리
# 매칭 과정에서 생긴 점수·임시 칼럼을 지우고, 선수 신원(이름·국적·포지션·구단·리그)은
# 가장 정확한 Transfermarkt 기준으로 통일한다. 결과: wage_tm_stats_FINAL_MASTER3.csv (5,104행 × 195열)

import pandas as pd

# 1. 마스터 데이터셋 로드
file_path = "/content/drive/MyDrive/wage_tm_stats_FINAL.csv"
df = pd.read_csv(file_path, low_memory=False)

print(f"현재 전체 컬럼 수: {df.shape[1]}개")

# 2. 제거할 컬럼 분류 정의

# (1) 결측치 대다수인 retry_ 관련 컬럼 전체
retry_cols = [col for col in df.columns if 'retry' in col]

# (2) 매칭용 중간 계산/스코어/임시 ID 컬럼들
matching_meta_cols = [
    'wage_row_id', 'tm_row_id', 'player_key', 'team_key',
    'match_status', 'match_reason', 'match_score', 'rule_passed',
    'match_status_final', 'match_source', 'join_player_name',
    'name_score', 'team_score', 'age_diff'
]

# (3) [추가] 정확도가 낮고 중복되는 스탯 데이터셋 쪽의 기본 신원 컬럼들
# 이 컬럼들을 지워야 연봉/TM 기준의 정확한 신원 정보만 남습니다.
duplicate_stat_identity_cols = [
    'stat_player',   # 스탯용 이름 (정확도 낮음 -> player 컬럼 사용)
    'stat_team',     # 직전 시즌 팀 (혼선 유발 -> squad 컬럼 사용)
    'stat_nation_',  # 스탯용 국적 (nation 컬럼 사용)
    'stat_age_',     # 스탯용 나이 (age 컬럼 사용)
    'stat_born_',    # 스탯용 출생연도 (date_of_birth 사용)
    'stat_pos_'      # 스탯용 포지션 (pos 컬럼 사용)
]

# (4) 모든 제거 대상 컬럼 합치기 (실제 존재하는 컬럼만)
cols_to_drop = list(set(retry_cols + matching_meta_cols + duplicate_stat_identity_cols))
cols_to_drop = [col for col in cols_to_drop if col in df.columns]

# 3. 컬럼 드롭 실행
df_analytics = df.drop(columns=cols_to_drop)

print(f"정제 후 최종 컬럼 수: {df_analytics.shape[1]}개")
print(f"총 {len(cols_to_drop)}개의 불필요/중복 컬럼(스탯 신원 정보 포함)이 확실하게 제거되었습니다.")

# 4. 분석용 핵심 데이터셋으로 최종 저장
output_path = "/content/drive/MyDrive/wage_tm_stats_ANALYTICS_READY.csv"
df_analytics.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"최종 파일 저장 완료: {output_path}")

# ---------------------------------------------------------------------

import pandas as pd

# 1. 이전 단계에서 저장한 ANALYTICS_READY 파일 로드
file_path = "/content/drive/MyDrive/wage_tm_stats_ANALYTICS_READY.csv"
df = pd.read_csv(file_path, low_memory=False)

print(f"현재 데이터 형상: {df.shape}")

# 2. [수정 완료] 정확도가 높은 TM 신원을 살리고, 연봉 데이터 쪽의 중복을 지웁니다.
final_drop_cols = [
    'player',               # 연봉 데이터의 닉네임/축약형 이름 제거 (대신 player_name_tm을 마스터로 사용)
    'age',                  # 연봉 데이터의 나이 제거 (대신 TM의 date_of_birth와 스탯 연도로 정밀 계산 가능)
    'age_round_wage', 'age_round_tm', 'age_round', # 매칭용 단순 반올림 나이 제거
    'season_tm',            # master 시즌 컬럼(season)이 있으므로 중복 제거
    'season_code_wage', 'season_code_tm', 'season_code', # 시스템용 코드 제거
    'name_key', 'nation_key' # 매칭용 임시 텍스트 키 제거
]

# 3. 데이터셋에 존재하는 컬럼만 선별하여 드롭
cols_to_drop = [col for col in final_drop_cols if col in df.columns]
df_final_master = df.drop(columns=cols_to_drop)

# 4. 분석할 때 알아보기 편하게 'player_name_tm' 컬럼의 이름을 'player'로 변경 (선택사항)
# 만약 최종 파일의 이름 컬럼명이 그냥 'player'인 것이 직관적이라면 아래 주석을 해제해 주세요.
# df_final_master = df_final_master.rename(columns={'player_name_tm': 'player'})

print(f"최종 정제 후 데이터 형상: {df_final_master.shape}")
print(f"제거된 중복/축약형 컬럼 수: {len(cols_to_drop)}개")

# 5. 머신러닝/통계분석 프로세스에 바로 투입할 마스터 데이터셋 저장
final_output_path = "/content/drive/MyDrive/wage_tm_stats_FINAL_MASTER.csv"
df_final_master.to_csv(final_output_path, index=False, encoding="utf-8-sig")

print(f"최종 마스터 파일 저장 완료! 경로: {final_output_path}")

# ---------------------------------------------------------------------

import pandas as pd

# 1. 정제된 마스터 데이터셋 로드
file_path = "/content/drive/MyDrive/wage_tm_stats_FINAL_MASTER.csv"
df = pd.read_csv(file_path, low_memory=False)

print(f"현재 데이터 형상: {df.shape}")

# 2. 맨 앞으로 보낼 신원 및 시즌 컬럼 순서 정의
front_cols = [
    # [시즌 정보]
    'season', 'prev_season', 'stat_season',

    # [인적 신원 정보]
    'player_name_tm', 'date_of_birth', 'age_at_season_start',
    'nation', 'country_of_citizenship',

    # [포지션 및 소속 정보]
    'pos', 'position', 'sub_position',
    'squad', 'club_name_tm', 'league_name', 'stat_league',

    # [핵심 경제/타겟 지표 - 보기 편하게 연이어 배치]
    'annual_wage_eur', 'wage_diff_eur', 'wage_change_pct',
    'season_market_value_in_eur', 'club_market_value_in_eur'
]

# 3. 안전한 정렬 프로세스 (정의한 컬럼 중 실제 데이터에 존재하는 것만 선별)
existing_front = [col for col in front_cols if col in df.columns]
remaining_cols = [col for col in df.columns if col not in existing_front]

# 최종 순서 결합
final_column_order = existing_front + remaining_cols
df_reordered = df[final_column_order]

print(f"컬럼 정렬 완료! 맨 앞 5개 컬럼: {list(df_reordered.columns[:5])}")

# 4. 정렬된 마스터 데이터셋으로 최종 저장
output_path = "/content/drive/MyDrive/wage_tm_stats_FINAL_MASTER2.csv"
df_reordered.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"최종 파일 저장 완료! 경로: {output_path}")

# ---------------------------------------------------------------------

import pandas as pd

# 1. 이전 단계의 데이터셋 로드
file_path = "/content/drive/MyDrive/wage_tm_stats_FINAL_MASTER2.csv"
df = pd.read_csv(file_path, low_memory=False)

print(f"현재 데이터 형상: {df.shape}")

# 2. 일관성이 떨어지거나 중복되는 연봉/스탯 쪽 컬럼 드롭 리스트 정의
redundant_cols = [
    'nation',        # country_of_citizenship (TM) 선택으로 제거
    'stat_league',   # league_name (TM) 선택으로 제거
    'pos',           # position (TM) 선택으로 제거
    'squad'          # club_name_tm (TM) 선택으로 제거
]

# 실제로 데이터프레임에 존재하는 컬럼만 안전하게 제거
cols_to_drop = [col for col in redundant_cols if col in df.columns]
df_cleaned = df.drop(columns=cols_to_drop)

# 3. [보너스] 살아남은 컬럼 중 보기 편하게 이름을 직관적으로 변경 (선택 사항)
# 조원들과 소통할 때 더 편하도록 정해진 마스터 컬럼명을 직관적으로 바꿔줍니다.
rename_dict = {
    'player_name_tm': 'player_name',
    'country_of_citizenship': 'nationality',
    'club_name_tm': 'club_name',
    'league_name': 'league'
}
df_cleaned = df_cleaned.rename(columns=rename_dict)

# 4. 맨 앞으로 배치할 최종 신원/시즌 컬럼 순서 재배치
front_cols = [
    # 시즌 정보
    'season', 'prev_season', 'stat_season',
    # 인적 신원 (TM 기준 마스터만 생존)
    'player_name', 'date_of_birth', 'age_at_season_start', 'nationality',
    # 포지션 및 소속 정보 (TM 기준 마스터만 생존)
    'position', 'sub_position', 'club_name', 'league'
]

existing_front = [col for col in front_cols if col in df_cleaned.columns]
remaining_cols = [col for col in df_cleaned.columns if col not in existing_front]

df_final = df_cleaned[existing_front + remaining_cols]

# 5. 최종 결과 확인 및 저장
print(f"중복 제거 완료! 최종 데이터 형상: {df_final.shape} (기존 199개 -> 195개 컬럼으로 압축)")
print(f"맨 앞 배치 컬럼 확인:\n{list(df_final.columns[:11])}")

final_output_path = "/content/drive/MyDrive/wage_tm_stats_FINAL_MASTER3.csv"
df_final.to_csv(final_output_path, index=False, encoding="utf-8-sig")
print(f"완벽하게 정제된 마스터 파일 저장 완료! 경로: {final_output_path}")

# ---------------------------------------------------------------------

