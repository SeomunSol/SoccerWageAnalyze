# 12. 시즌 중 이적: 같은 선수, 같은 시즌에 두 구단에서 받은 연봉 비교 (보조 분석)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
BASE    = "/content/drive/MyDrive/"
OUT_DIR = BASE + "transfer_analysis/"
os.makedirs(OUT_DIR, exist_ok=True)

# ===== [셀 7 수정] 키에 나이 추가 → 동명이인(로드리 등) 분리 =====
from rapidfuzz import process, fuzz
from unidecode import unidecode

WAGE = BASE + "playerwage_final_3_seasons.csv"
TM   = BASE + "transfermarkt_big5_player_season_23_26.csv"

w = pd.read_csv(WAGE)
w = w[w["annual_wage_eur"] > 0].copy()
w["age_num"] = pd.to_numeric(w["age"], errors="coerce").round()
w["key"] = w["player"].astype(str) + "_" + w["nation"].astype(str) + "_" + w["age_num"].astype(str)
multi = w.groupby(["key", "season"])["squad"].transform("nunique") > 1
mid = w[multi].copy()
print("시즌 중 팀이 2개인 선수-시즌:", mid.groupby(["key", "season"]).ngroups, "건")

# 로드리처럼 나이가 다른 동명이인은 이제 분리되는지 확인
print(w[w["player"].isin(["Rodri", "David López"])][["player", "nation", "age", "squad", "season", "annual_wage_eur"]])

# ===== [셀 8 수정] 팀 약칭 별칭 사전 추가 =====
tm = pd.read_csv(TM)
tm["season_str"] = tm["season"].astype(int).astype(str) + "-" + (tm["season"].astype(int) + 1).astype(str)
club_val = tm.groupby(["season_str", "club_name_tm"])["club_market_value_in_eur"].max().reset_index()

ALIAS = {   # 연봉 데이터 약칭 → TM 정식명에 들어 있는 단어
    "rennes": "stade rennais", "wolves": "wolverhampton", "lyon": "olympique lyonnais",
    "inter": "internazionale", "gladbach": "monchengladbach", "st pauli": "st pauli",
    "auxerre": "auxerroise", "lorient": "lorient", "psg": "paris saint germain",
    "paris s g": "paris saint germain", "atletico madrid": "atletico de madrid",
    "betis": "real betis", "leverkusen": "bayer 04 leverkusen", "milan": "associazione calcio milan",
    "roma": "associazione sportiva roma", "napoli": "societa sportiva calcio napoli",
}
SUFFIX = ["football club", "club de futbol", "fc", "cf", "calcio", "sad", "ac", "afc"]
def clean_club(s):
    s = unidecode(str(s)).lower().replace("-", " ").replace(".", " ")
    s = " ".join(s.split())
    s = ALIAS.get(s, s)
    for x in SUFFIX:
        s = s.replace(x, " ")
    return " ".join(s.split())
club_val["clean"] = club_val["club_name_tm"].map(clean_club)

def lookup_value(squad, season):
    pool = club_val[club_val["season_str"] == season]
    if pool.empty:
        return np.nan, None, 0
    hit = process.extractOne(clean_club(squad), pool["clean"].tolist(), scorer=fuzz.token_set_ratio)
    if hit is None or hit[1] < 80:
        return np.nan, None, hit[1] if hit else 0
    row = pool.iloc[hit[2]]
    return row["club_market_value_in_eur"], row["club_name_tm"], hit[1]

mid[["club_value", "club_name_tm", "club_match_score"]] = mid.apply(
    lambda r: lookup_value(r["squad"], r["season"]), axis=1, result_type="expand")
mid.to_csv(OUT_DIR + "midseason_rows.csv", index=False, encoding="utf-8-sig")
print("구단가치 매칭 실패:", mid["club_value"].isna().sum(), "행")
print(mid[mid["club_value"].isna()][["squad", "season"]].drop_duplicates().to_string())

# ===== [셀 9] 같은 선수·같은 시즌: 비싼 구단 vs 싼 구단 연봉 비교 =====
rows = []
for (k, s), g in mid.dropna(subset=["club_value"]).groupby(["key", "season"]):
    if g["club_name_tm"].nunique() < 2:
        continue
    g = g.sort_values("club_value")
    lo, hi = g.iloc[0], g.iloc[-1]
    rows.append({"player": hi["player"], "season": s,
                 "club_low": lo["club_name_tm"], "club_high": hi["club_name_tm"],
                 "value_low": lo["club_value"], "value_high": hi["club_value"],
                 "wage_low_club": lo["annual_wage_eur"], "wage_high_club": hi["annual_wage_eur"]})
p = pd.DataFrame(rows)
print(f"비교 가능한 시즌 중 이적: {len(p)}건")

if len(p):
    p["club_value_ratio"] = p["value_high"] / p["value_low"]
    p["wage_ratio"] = p["wage_high_club"] / p["wage_low_club"]      # >1 = 비싼 구단에서 더 받음
    p.to_csv(OUT_DIR + "midseason_pairs.csv", index=False, encoding="utf-8-sig")
    print("비싼 구단 쪽 연봉이 더 높은 비율:", f"{(p['wage_ratio'] > 1).mean():.1%}")
    print("연봉 비율 중앙값:", round(p["wage_ratio"].median(), 2),
          "/ 구단가치 비율 중앙값:", round(p["club_value_ratio"].median(), 2))
    if len(p) >= 5:
        slope = np.polyfit(np.log(p["club_value_ratio"]), np.log(p["wage_ratio"]), 1)[0]
        print("log(연봉 비율) ~ log(구단가치 비율) 기울기:", round(slope, 2))
    print(p.sort_values("wage_ratio", ascending=False).round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(p["club_value_ratio"], p["wage_ratio"], color="#2F6FB0", s=35, alpha=0.8)
    for _, r in p.iterrows():
        ax.annotate(r["player"], (r["club_value_ratio"], r["wage_ratio"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(1, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("Club value ratio (richer club / poorer club)")
    ax.set_ylabel("Wage ratio (wage at richer club / poorer club)")
    ax.set_title("Same player, same season: wage at two clubs")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT_DIR + "midseason_wage_vs_club.png", dpi=200); plt.show()

print("\n저장 폴더:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)

