# 02. 연봉 데이터 수집 · 통합
# 드라이브 wage 폴더의 시즌·리그별 구글시트를 읽어 하나로 합친 뒤(playerwage_all.csv),
# 선수별 전 시즌 연봉 변화를 계산하고(playerwage_fixed.csv), 분석 시즌 23/24~25/26 만 남긴다(playerwage_final_3_seasons.csv).
# 구글시트를 gspread 로 읽기 때문에 코랩에서 실행한다.

# ---------------------------------------------------------------------
# 2-1. 연봉 시트 통합
# ---------------------------------------------------------------------
import os
import re
import time
import pandas as pd
import gspread
from google.colab import auth
from google.auth import default

# 1. 구글 스프레드시트 인증 및 마운트
auth.authenticate_user()
creds, _ = default()
gc = gspread.authorize(creds)

WAGE_DIR = "/content/drive/MyDrive/wage"

# 파일명 앞의 숫자 쌍을 감지하여 시즌 포맷 변경 (예: "23_EPL" -> "2022-2023")
def detect_season(name):
    m = re.search(r"^(\d{2})_", name)
    if m:
        end_year = int(m.group(1))
        start_year = end_year - 1
        return f"20{start_year}-20{end_year}"
    return None

def detect_league(name):
    n = name.lower()
    if "epl" in n or "premier" in n: return "Premier League"
    if "bunde" in n: return "Bundesliga"
    if "laliga" in n or "la liga" in n: return "La Liga"
    if "ligue" in n: return "Ligue 1"
    if "seri" in n: return "Serie A"
    return None

def parse_eur(x):
    if not isinstance(x, str): return float(x) if (pd.notna(x) and x != "") else None
    m = re.search(r"€\s*([\d,]+)", x)
    if m: return float(m.group(1).replace(",", ""))
    m = re.search(r"([\d,]{4,})", x)
    return float(m.group(1).replace(",", "")) if m else None

def pick(cols, *keys):
    for c in cols:
        cl = str(c).lower()
        if all(k in cl for k in keys): return c
    return None

def open_sheet(title, tries=3):
    for _ in range(tries):
        try: return gc.open(title)
        except gspread.exceptions.SpreadsheetNotFound: return None
        except gspread.exceptions.APIError: time.sleep(5)
    return None

# 2. 파일 목록 조회 및 처리
files = [f for f in os.listdir(WAGE_DIR) if f.lower().endswith(".gsheet")]
print("총 .gsheet:", len(files))
rows = []

for fn in sorted(files):
    title = fn.rsplit(".gsheet", 1)[0]
    season, league = detect_season(title), detect_league(title)

    if not season:
        print(f"시즌 인식 실패 (스킵): {fn}")
        continue

    sh = open_sheet(title)
    if sh is None: print("열기실패:", fn); continue

    try:
        vals = sh.sheet1.get_all_values()
    except Exception as e:
        print("읽기실패:", fn, str(e)[:50]); continue

    if len(vals) < 2: continue

    df = pd.DataFrame(vals[1:], columns=vals[0])
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    cols = list(df.columns)
    pcol = pick(cols, "player") or pick(cols, "name")

    if not pcol:
        print("스킵(팀단위):", fn)
        continue

    wk, an = pick(cols, "weekly"), pick(cols, "annual")
    scol = pick(cols, "squad") or pick(cols, "team")

    # 국적 컬럼 매칭 기준 강화 ("nation" 또는 "nat" 또는 "country"까지 대응)
    ncol = pick(cols, "nation") or pick(cols, "nat") or pick(cols, "country")
    if not ncol:
        print(f"국적 컬럼 탐지 실패 (결측치 원인 가능성): {fn} -> 보유컬럼: {cols}")

    acol = pick(cols, "age")

    sub = pd.DataFrame({
        "player": df[pcol],
        "nation": df[ncol] if ncol else pd.NA,
        "pos":    df[pick(cols, "pos")] if pick(cols, "pos") else None,
        "squad":  df[scol] if scol else None,
        "age":    df[acol] if acol else None,
        "weekly_wage_eur": df[wk].map(parse_eur) if wk else None,
        "annual_wage_eur": df[an].map(parse_eur) if an else None,
    })

    sub["league"], sub["season"] = league, season

    # Fbref 특유의 중간 테이블 헤더 행('Player', 'Nation'이 데이터 중간에 문자열로 들어간 것) 필터링
    p = sub["player"].astype(str).str.strip()
    sub = sub[p.ne("") & p.str.lower().ne("player")]

    # 국적 데이터 양끝 공백 제거, 문자열 "None"/"nan" 은 결측치로 치환
    if ncol and "nation" in sub.columns:
        sub["nation"] = sub["nation"].astype(str).str.strip()
        sub["nation"] = sub["nation"].replace({"None": pd.NA, "nan": pd.NA, "": pd.NA})

    sub = sub[sub["weekly_wage_eur"].notna() | sub["annual_wage_eur"].notna()]

    rows.append(sub)
    print(f"OK {str(season):9} {str(league):14} {len(sub):4}명 <- {fn}")
    time.sleep(1)

# 3. 단일 파일로 수직 통합 및 시즌별 정렬 저장
if not rows:
    print("처리된 시트 없음 — 인증/권한 및 파일명을 확인해 주세요.")
else:
    wages = pd.concat(rows, ignore_index=True)
    wages = wages.sort_values(by=["season", "league", "player"], ascending=[True, True, True]).reset_index(drop=True)

    out_path = "/content/drive/MyDrive/playerwage_all.csv"
    wages.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"저장 완료: {out_path}  ({wages.shape[0]}행 × {wages.shape[1]}열)")
    print(wages.pivot_table(index="season", columns="league", values="player", aggfunc="count", fill_value=0))


# ---------------------------------------------------------------------
# 2-2. 전 시즌 대비 연봉 변화
# ---------------------------------------------------------------------
import pandas as pd

df = pd.read_csv('/content/drive/MyDrive/playerwage_all.csv')

# 1. 정렬할 때 이름, 국적 외에 '나이'를 추가합니다.
# 나이(age)를 넣으면 동명이인이라도 나이가 다르면 서로 다른 그룹으로 분리됩니다.
df = df.sort_values(by=['player', 'nation', 'age','season']).reset_index(drop=True)

# 2. groupby 안에도 'age'를 추가하여 묶어줍니다.
# 축구 선수는 매년 나이를 먹으므로 사실 age로 묶으면 연도가 바뀔 때 끊길 수 있습니다.
# 그래서 가장 확실한 방법은 [이름, 국적, 포지션] 조합으로 묶는 것입니다. (포지션은 거의 변하지 않으니까요)

df['prev_annual_wage_eur'] = df.groupby(['player', 'nation', 'pos'])['annual_wage_eur'].shift(1)
df['prev_season'] = df.groupby(['player', 'nation', 'pos'])['season'].shift(1)

# 3. 연봉 변화액 및 변화율 계산
df['wage_diff_eur'] = df['annual_wage_eur'] - df['prev_annual_wage_eur']
df['wage_change_pct'] = ((df['wage_diff_eur'] / df['prev_annual_wage_eur']) * 100).round(2)

# 4. 결과 출력 및 저장
output_cols = ['player', 'nation', 'age', 'pos', 'squad', 'season', 'prev_season', 'annual_wage_eur', 'wage_diff_eur', 'wage_change_pct']
result_df = df[output_cols]
result_df.to_csv('/content/drive/MyDrive/playerwage_fixed.csv', index=False)

# ---------------------------------------------------------------------
# 2-3. 분석 시즌(23/24~25/26)만 남기기
# ---------------------------------------------------------------------
import pandas as pd

# 1. 이전 단계에서 생성한 파일 불러오기
df = pd.read_csv('/content/drive/MyDrive/playerwage_fixed.csv')

print("=== [필터링 전] 전체 데이터 구조 및 결측치 확인 ===")
print(df.isna().sum())
print("-" * 50)

# 2. 사용할 3개 시즌 정의 (23/24, 24/25, 25/26)
target_seasons = ['2023-2024', '2024-2025', '2025-2026']

# 3. 데이터 필터링
# 22-23 시즌에 계산된 '변화량' 데이터는 고스란히 유지하면서 행(Row)만 필터링합니다.
final_df = df[df['season'].isin(target_seasons)].reset_index(drop=True)

# 4. 필터링 후 남은 결측치(NaN) 처리 가이드
# 23-24 시즌에 '커리어 처음'으로 데이터가 잡힌 선수들은 여전히 변화액이 NaN입니다.
# 분석 모델(회귀분석 등)에 넣기 위해 이 NaN들을 0으로 채우거나 제거해야 합니다.
# 여기서는 변화가 없었던 것(0)으로 채우는 방식을 예시로 듭니다. (원치 않으시면 이 줄을 제외하셔도 됩니다)
# final_df['wage_diff_eur'] = final_df['wage_diff_eur'].fillna(0)
# final_df['wage_change_pct'] = final_df['wage_change_pct'].fillna(0)

print("=== [필터링 후] 최종 데이터 구조 및 결측치 확인 ===")
print(final_df.isna().sum())
print("-" * 50)

# 5. 최종 결과 저장
final_df.to_csv('/content/drive/MyDrive/playerwage_final_3_seasons.csv', index=False)
print(f"필터링 완료! 최종 {final_df.shape[0]}개의 데이터가 '/content/drive/MyDrive/playerwage_final_3_seasons.csv'로 저장되었습니다.")