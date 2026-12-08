# 03. 연봉 ↔ Transfermarkt 매칭
# 시즌별로 나누고, 같은 팀 후보 안에서만 이름을 비교해 다른 팀 동명이인을 막는다.
# 사이트마다 나이 표기(20.7 / 20 / 21)가 달라 반올림 나이와 내림 나이를 모두 만들고 둘 중 작은 차이로 비교한다.
# 1차(팀 일치)에서 실패한 선수는 같은 국적 후보에서 더 엄격한 기준으로 한 번 더 찾는다.
# 이후 수동 검토를 거친 파일(wage_tm_FINAL_MATCHED_with_manual.csv)에서 잘못 붙은 TM 정보를 정리한다.

# ---------------------------------------------------------------------
# 3-1. 2단계 매칭 (팀 일치 → 국적 구제)
# ---------------------------------------------------------------------
import os
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
import unidecode

# 1. 데이터 로드 (본인 환경에 맞게 경로를 지정하세요)
fbref_path = "/content/drive/MyDrive/playerwage_final_3_seasons.csv"
tm_path = "/content/drive/MyDrive/transfermarkt_big5_player_season_23_26.csv"

df_fbref = pd.read_csv(fbref_path)
df_tm = pd.read_csv(tm_path)

# 축구선수 이름 예외 처리 사전
PLAYER_ALIAS_MAP = {
    "alex grimaldo": "alejandro grimaldo",
    "manuel agudo duran": "nolito",
    "gabriel gabigol barbosa": "gabriel barbosa",
}

# 국적 표기법 통일 사전 (ISO 3글자 -> 풀네임)
NATION_MAP = {
    "ARG": "Argentina", "ENG": "England", "FRA": "France", "GER": "Germany",
    "ESP": "Spain", "ITA": "Italy", "BRA": "Brazil", "POR": "Portugal",
    "NED": "Netherlands", "BEL": "Belgium", "CRO": "Croatia", "URU": "Uruguay",
    "COL": "Colombia", "SEN": "Senegal", "MAR": "Morocco", "NGA": "Nigeria",
    "CIV": "Cote d'Ivoire", "GHA": "Ghana", "TUR": "Turkey", "SCO": "Scotland",
    "WAL": "Wales", "NIR": "Northern Ireland", "IRL": "Ireland", "SRB": "Serbia",
    "DEN": "Denmark", "NOR": "Norway", "SWE": "Sweden", "SUI": "Switzerland",
    "AUT": "Austria", "POL": "Poland", "UKR": "Ukraine", "USA": "United States",
    "JPN": "Japan", "KOR": "Korea, South", "ALG": "Algeria", "TUN": "Tunisia"
}

# 2. 전처리 함수 정의
def clean_name(name):
    if pd.isna(name): return ""
    name = str(name).lower().strip()
    name = unidecode.unidecode(name).replace(".", "").replace("-", " ")
    return PLAYER_ALIAS_MAP.get(name, name)

def clean_squad(squad):
    if pd.isna(squad): return ""
    squad = str(squad).lower().strip()
    suffixes = ["fc", "football club", "cf", "calcio", "club de futbol", "union deportiva", "sad", "united", "athletic", "hotspur", "b"]
    for suf in suffixes:
        if squad.endswith(suf): squad = squad.rsplit(suf, 1)[0].strip()
        if squad.startswith(suf): squad = squad.split(suf, 1)[1].strip()
    return squad

def convert_nation(nation_str):
    if pd.isna(nation_str): return ""
    parts = str(nation_str).strip().split()
    if len(parts) >= 2:
        return NATION_MAP.get(parts[1].upper(), "")
    return ""

print("고도화된 전처리 및 매핑 작업 시작...")
df_fbref["clean_player"] = df_fbref["player"].apply(clean_name)
df_fbref["clean_squad"] = df_fbref["squad"].apply(clean_squad)
df_fbref["mapped_nation"] = df_fbref["nation"].apply(convert_nation)
df_fbref["age_int"] = df_fbref["age"].fillna(0).astype(int)

df_tm["clean_player"] = df_tm["player_name_tm"].apply(clean_name)
df_tm["clean_squad"] = df_tm["club_name_tm"].apply(clean_squad)
df_tm["match_season"] = df_tm["season"].apply(lambda x: f"{x}-{x+1}")
df_tm["age_round"] = df_tm["age_at_season_start"].round().fillna(0).astype(int)
df_tm["age_floor"] = (df_tm["age_at_season_start"].apply(np.floor).fillna(0).astype(int))

# 3. 2단계 하이브리드 매칭 루프 수행
matched_results = []
all_seasons = df_fbref["season"].unique()

print("1차(팀명 기반) 및 2차(국적 기반) 통합 매칭 진행 중...")
for season in all_seasons:
    fb_sub = df_fbref[df_fbref["season"] == season].copy()
    tm_sub = df_tm[df_tm["match_season"] == season].copy()

    if fb_sub.empty or tm_sub.empty:
        continue

    for fb_idx, fb_row in fb_sub.iterrows():
        fb_name = fb_row["clean_player"]
        fb_age = fb_row["age_int"]
        fb_squad = fb_row["clean_squad"]
        fb_nation = fb_row["mapped_nation"]

        if not fb_name:
            continue

        success = False

        # ----------------------------------------------------
        # 1단계: 소속팀(Squad) 기반 1차 필터링 및 매칭
        # ----------------------------------------------------
        if fb_squad:
            tm_same_club = tm_sub[
                (tm_sub["clean_squad"].str.contains(fb_squad, regex=False)) |
                (fb_squad == tm_sub["clean_squad"]) |
                (tm_sub["clean_squad"].apply(lambda x: fuzz.ratio(fb_squad, x) >= 75))
            ]

            if not tm_same_club.empty:
                tm_choices = tm_same_club["clean_player"].tolist()
                tm_indices = tm_same_club.index.tolist()
                matches = process.extract(fb_name, tm_choices, scorer=fuzz.token_sort_ratio, limit=1)

                if matches:
                    matched_name, score, list_idx = matches[0]
                    actual_tm_idx = tm_indices[list_idx]
                    tm_row = tm_same_club.loc[actual_tm_idx]

                    age_diff_round = abs(fb_age - tm_row["age_round"])
                    age_diff_floor = abs(fb_age - tm_row["age_floor"])
                    min_age_diff = min(age_diff_round, age_diff_floor)

                    # 팀이 보장되었을 때의 매칭 기준
                    if (score >= 88 and min_age_diff <= 2) or (score >= 75 and min_age_diff <= 1):
                        matched_results.append({
                            "fbref_index": fb_idx, "tm_index": actual_tm_idx, "match_score": round(score, 1), "match_type": "1차(팀일치)"
                        })
                        success = True

        # ----------------------------------------------------
        # 2단계 [구제]: 1차 실패자 중 국적(Citizenship) 기반 2차 매칭
        # ----------------------------------------------------
        if not success and fb_nation: # 1차 매칭에 실패했고, 국적 정보가 존재하는 경우
            tm_same_nation = tm_sub[tm_sub["country_of_citizenship"] == fb_nation]

            if not tm_same_nation.empty:
                tm_choices = tm_same_nation["clean_player"].tolist()
                tm_indices = tm_same_nation.index.tolist()
                matches = process.extract(fb_name, tm_choices, scorer=fuzz.token_sort_ratio, limit=1)

                if matches:
                    matched_name, score, list_idx = matches[0]
                    actual_tm_idx = tm_indices[list_idx]
                    tm_row = tm_same_nation.loc[actual_tm_idx]

                    age_diff_round = abs(fb_age - tm_row["age_round"])
                    age_diff_floor = abs(fb_age - tm_row["age_floor"])
                    min_age_diff = min(age_diff_round, age_diff_floor)

                    # 팀명이 다를 수 있으므로 더 엄격한 보수적 기준 적용 (이름 85점 이상 + 나이 마진 1살 이하)
                    if score >= 85 and min_age_diff <= 1:
                        matched_results.append({
                            "fbref_index": fb_idx, "tm_index": actual_tm_idx, "match_score": round(score, 1), "match_type": "2차(국적구제)"
                        })

# 4. 데이터셋 결합
if matched_results:
    df_matches = pd.DataFrame(matched_results)
    df_fbref_final = df_fbref.loc[df_matches["fbref_index"]].reset_index(drop=True)
    df_tm_final = df_tm.loc[df_matches["tm_index"]].drop(columns=["clean_player", "clean_squad", "match_season", "season"]).reset_index(drop=True)

    # 매칭 스코어와 매칭 타입 컬럼 결합
    df_meta = df_matches[["match_score", "match_type"]].reset_index(drop=True)

    final_merged_df = pd.concat([df_fbref_final, df_tm_final, df_meta], axis=1)
    final_merged_df = final_merged_df.drop(columns=["clean_player", "clean_squad", "mapped_nation", "age_int"])

    # 5. 저장
    master_output_path = "/content/drive/MyDrive/player_master_final_v2.csv"
    final_merged_df.to_csv(master_output_path, index=False, encoding="utf-8-sig")

    print("\n" + "="*50)
    print("하이브리드 2단계 매칭 완료!")
    print(f"최종 마스터 데이터 규모: {final_merged_df.shape[0]}행")
    print(df_meta["match_type"].value_counts()) # 1차 성공 건수와 2차 구제 건수 통계 출력
    print(f"저장 파일 경로: {master_output_path}")
    print("="*50)
else:
    print("매칭된 데이터가 전혀 없습니다. 조건을 확인해 주세요.")

# ---------------------------------------------------------------------
# 3-2. 수동 검토 파일 정리
# ---------------------------------------------------------------------
import pandas as pd
import numpy as np

# 1. 데이터 로드
df = pd.read_csv("/content/drive/MyDrive/wage_tm_FINAL_MATCHED_with_manual.csv")

# 2. 정제 규칙 적용
# 규칙 A: match_status가 'unmatched'인 행은 이름 점수가 낮고 타인이 섞여 있으므로 TM 컬럼들을 초기화
tm_columns = [col for col in df.columns if '_tm' in col or 'market_value' in col or 'score' in col]

# 진짜 매칭인 키케(Kike) 케이스 조건 정의 (이름 키가 'kike'이거나 실제 동일인인 경우 제외)
# 여기서는 안전하게 'unmatched' 상태이면서 name_score가 60 미만인 행 중, 진짜인 Kike만 제외하고 정제합니다.
incorrect_match_condition = (df['match_status'] == 'unmatched') & (df['name_score'] < 60) & (df['player'] != 'Kiké')

# 잘못 붙은 트랜스퍼마켓 데이터 컬럼들을 NaN(빈값)으로 강제 전환
df.loc[incorrect_match_condition, tm_columns] = np.nan

# 규칙 B: Kiké 데이터는 동일인이 맞으므로 사용자가 알아보기 쉽게 상태를 고쳐줌
df.loc[df['player'] == 'Kiké', 'match_status'] = 'matched_manual'
df.loc[df['player'] == 'Kiké', 'match_reason'] = 'verified_alias_kike_garcia'

# 3. 추가 매칭용 정규화 Key 컬럼 생성
# 다른 스탯 데이터셋과 조인할 때 대소문자나 특수문자로 터지지 않게 소문자 공백 제거 본명 키를 생성합니다.
df['join_player_name'] = df['player'].astype(str).str.lower().str.replace(r'[^a-zA-Z0-dict]', '', regex=True)

# 4. 저장
output_file = "/content/drive/MyDrive/wage_tm_FINAL_MATCHED_with_manual2.csv"
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("="*50)
print(f"정제 파이프라인 완료! 파일 저장됨: {output_file}")
print(f"-> 렌(Rennes) 등 오매칭 {len(df[incorrect_match_condition])}개 행의 잘못된 TM 데이터 제거 완료 (unmatched 빈값 전환)")
print(f"-> 키케(Kiké) 선수 3개 행은 정상 데이터로 구조 보존 완료")
print("="*50)