# 07. EDA · 변수 선택 (구단 ID 제거 후 재실행본)
# 구단 ID 가 숫자 변수로 학습되고, '상관 0 제거'가 실제로는 하나도 거르지 못한 문제를 고친 버전.
# 구단 ID 제거 → 포지션별 연봉 상관 TOP10 히트맵 → 약한 상관(|r|<0.05) 제거 → |r|>0.85 페어 제거 → VIF>10 반복 제거

# =====================================================================
# EDA v3 : ① 팀 ID만 제거 → ② 포지션별 히트맵 → ③ 상관 필터링(약한 상관 + |r|>0.85) → ④ VIF
# 모든 결과는 MyDrive/eda_v3/ 에 파일로 저장
# =====================================================================

# ===== [셀 0] 설정 =====
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE    = "/content/drive/MyDrive/"
IN_PATH = BASE + "wage_tm_stats_minutes_gt450_NO_GK_MISSING_HANDLED_LOG_WAGE.csv"
OUT_DIR = BASE + "eda_v3/"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET    = "log_annual_wage_eur"
POS_COL   = "pos_group"
POSITIONS = ["FW", "MF", "DF"]

WEAK_TH = 0.05   # |r(연봉)| < 0.05 → 약한 상관 제거
HIGH_TH = 0.85   # 독립변수끼리 |r| > 0.85 → 한쪽 제거
VIF_TH  = 10     # VIF > 10 → 반복 제거

# 이전 모델링(NO_MARKET)과 맞추려면 True: 선수 시장가치는 피처에서 제외(파일에는 남김)
EXCLUDE_PLAYER_MARKET = True

# 가설 검증용 변수는 자동 제거에서 보호 (존재하는 것만 적용)
PROTECT_COMMON = ["age_at_season_start", "tm_minutes_played", "club_market_value_in_eur"]  # H1, H2, H5
PROTECT_POS = {
    "FW": ["stat_Performance_Gls", "stat_Expected_xG", "stat_Performance_Ast", "stat_KP_",
           "stat_Standard_SoT%", "stat_Take-Ons_Succ%"],
    "MF": ["stat_Total_Cmp%", "stat_KP_", "stat_Progression_PrgP", "stat_Carries_PrgC"],
    "DF": ["stat_Aerial Duels_Won%", "stat_Int_", "stat_Challenges_Tkl%",
           "stat_Performance_CrdY", "stat_Performance_CrdR"],
}
# 도메인 판단으로 강제 제거할 변수 (③ 결과의 pairs 파일 보고 채운 뒤 ③부터 재실행)
MANUAL_DROP = {"FW": [], "MF": [], "DF": []}


# ===== [셀 1] ① 팀 인덱스(ID)만 제거 + 저장 =====
df = pd.read_csv(IN_PATH, low_memory=False)
print("원본:", df.shape)

ID_COLS = ["player_club_id", "prev_player_club_id"]
df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
print("팀 ID 제거 후:", df.shape)

STEP1_PATH = OUT_DIR + "step1_NO_TEAM_ID.csv"
df.to_csv(STEP1_PATH, index=False, encoding="utf-8-sig")

# 피처 목록 (숫자형 전부, 타깃/원 연봉 제외)
EXCLUDE = [TARGET, "annual_wage_eur"]
if EXCLUDE_PLAYER_MARKET:
    EXCLUDE.append("season_market_value_in_eur")
FEATURES = [c for c in df.select_dtypes("number").columns if c not in EXCLUDE]
META = [c for c in df.columns if c not in FEATURES]          # 문자형 + 타깃 등은 그대로 따라감
print("피처 수:", len(FEATURES))

# 팀 관련 칼럼 확인 결과도 저장
team_cols = [c for c in df.columns if any(k in c.lower() for k in ["club", "team", "league", "transfer", "market"])]
pd.DataFrame({"dtype": df[team_cols].dtypes.astype(str), "nunique": df[team_cols].nunique(),
              "used_as_feature": [c in FEATURES for c in team_cols]}) \
  .to_csv(OUT_DIR + "step1_team_columns_check.csv", encoding="utf-8-sig")

def protect_for(pos):
    return [c for c in PROTECT_COMMON + PROTECT_POS.get(pos, []) if c in FEATURES]


# ===== [셀 2] ② 연봉 분포 + 포지션별 상관 TOP10 히트맵 =====
SEQ = "#2F6FB0"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].hist(df["annual_wage_eur"] / 1e6, bins=50, color=SEQ, edgecolor="white", linewidth=0.5)
axes[0].set_title(f"Before: annual wage (skew = {df['annual_wage_eur'].skew():.2f})")
axes[0].set_xlabel("Annual wage (M EUR)"); axes[0].set_ylabel("Players")
axes[1].hist(df[TARGET], bins=50, color=SEQ, edgecolor="white", linewidth=0.5)
axes[1].set_title(f"After: log1p(annual wage) (skew = {df[TARGET].skew():.2f})")
axes[1].set_xlabel("log1p(Annual wage)")
for ax in axes:
    ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT_DIR + "step2_wage_hist_before_after.png", dpi=200); plt.show()

corr_all = []
for pos in POSITIONS:
    sub = df[df[POS_COL] == pos]
    r = sub[FEATURES].corrwith(sub[TARGET])
    corr_all.append(pd.DataFrame({"pos_group": pos, "feature": r.index, "r_with_log_wage": r.values,
                                  "abs_r": r.abs().values}))
    top = r.dropna().reindex(r.dropna().abs().sort_values(ascending=False).index).head(10)
    print(f"\n[{pos}] n={len(sub)} 연봉 상관 TOP10\n{top.round(3).to_string()}")

    cols = [TARGET] + top.index.tolist()
    plt.figure(figsize=(10, 8))
    sns.heatmap(sub[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, annot_kws={"size": 8}, cbar_kws={"shrink": 0.7})
    plt.title(f"{pos}: log wage vs top-10 correlated features (n={len(sub)})")
    plt.tight_layout(); plt.savefig(OUT_DIR + f"step2_{pos}_top10_heatmap.png", dpi=200); plt.show()

corr_all = pd.concat(corr_all).sort_values(["pos_group", "abs_r"], ascending=[True, False])
corr_all.to_csv(OUT_DIR + "step2_corr_with_wage_ALL.csv", index=False, encoding="utf-8-sig")   # 전체 상관
corr_all.groupby("pos_group").head(10) \
        .to_csv(OUT_DIR + "step2_corr_with_wage_TOP10.csv", index=False, encoding="utf-8-sig")


# ===== [셀 3] ③ 상관 필터링: 약한 상관 제거 → |r|>0.85 페어 제거 =====
def weak_filter(sub, feats, pos):
    protect = protect_for(pos)
    r = sub[feats].corrwith(sub[TARGET])
    weak = [c for c in feats if (pd.isna(r[c]) or abs(r[c]) < WEAK_TH) and c not in protect]
    log = pd.DataFrame({"pos_group": pos, "feature": weak, "r_with_log_wage": r[weak].values})
    return [c for c in feats if c not in weak], log

def high_corr_filter(sub, feats, pos):
    protect, manual = protect_for(pos), MANUAL_DROP.get(pos, [])
    r_t = sub[feats].corrwith(sub[TARGET]).abs()
    cm = sub[feats].corr().abs()
    upper = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool))
    pairs = upper.stack().reset_index()
    pairs.columns = ["var1", "var2", "abs_r"]
    pairs = pairs[pairs["abs_r"] > HIGH_TH].sort_values("abs_r", ascending=False)

    dropped, log = set(), []
    for _, p in pairs.iterrows():
        a, b = p["var1"], p["var2"]
        if a in dropped or b in dropped:
            continue
        if a in manual:   d, why = a, "manual"
        elif b in manual: d, why = b, "manual"
        elif a in protect and b in protect:
            log.append([pos, a, b, p["abs_r"], r_t[a], r_t[b], None, "둘 다 보호 → 유지"]); continue
        elif a in protect: d, why = b, f"{a} 보호"
        elif b in protect: d, why = a, f"{b} 보호"
        else:
            d = a if r_t[a] < r_t[b] else b
            why = "연봉 상관 낮은 쪽 제거"
        dropped.add(d)
        log.append([pos, a, b, p["abs_r"], r_t[a], r_t[b], d, why])
    log = pd.DataFrame(log, columns=["pos_group", "var1", "var2", "abs_r_pair",
                                     "abs_r_var1_wage", "abs_r_var2_wage", "dropped", "reason"])
    return [c for c in feats if c not in dropped], log

step3, weak_logs, pair_logs, s3_summary = {}, [], [], []
for pos in POSITIONS:
    sub = df[df[POS_COL] == pos]
    f1, wlog = weak_filter(sub, FEATURES, pos)
    f2, plog = high_corr_filter(sub, f1, pos)
    step3[pos] = f2
    weak_logs.append(wlog); pair_logs.append(plog)
    s3_summary.append([pos, len(FEATURES), len(FEATURES) - len(f1), len(f1), len(f1) - len(f2), len(f2)])
    print(f"[{pos}] {len(FEATURES)} → 약한상관 −{len(FEATURES)-len(f1)} → {len(f1)} → |r|>{HIGH_TH} −{len(f1)-len(f2)} → {len(f2)}")
    sub[META + f2].to_csv(OUT_DIR + f"step3_{pos}_CORR_FILTERED.csv", index=False, encoding="utf-8-sig")

pd.concat(weak_logs).to_csv(OUT_DIR + "step3_weak_removed.csv", index=False, encoding="utf-8-sig")
pd.concat(pair_logs).to_csv(OUT_DIR + "step3_high_corr_pairs.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(s3_summary, columns=["pos_group", "start", "weak_removed", "after_weak",
                                  "pair_removed", "after_pair"]) \
  .to_csv(OUT_DIR + "step3_summary.csv", index=False, encoding="utf-8-sig")


# ===== [셀 4] ④ VIF 반복 제거 =====
def vif_series(X):
    X = X.loc[:, X.std(ddof=0) > 0]
    corr = np.corrcoef(X.values, rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=X.columns)   # 표준화 X의 VIF

def vif_filter(sub, feats, pos):
    protect, feats, removed = protect_for(pos), list(feats), []
    while True:
        v = vif_series(sub[feats]); feats = v.index.tolist()
        cand = v.drop(index=[c for c in protect if c in v.index]).sort_values(ascending=False)
        if cand.empty or cand.iloc[0] <= VIF_TH:
            break
        removed.append([pos, cand.index[0], round(cand.iloc[0], 2)])
        feats.remove(cand.index[0])
    return feats, vif_series(sub[feats]).sort_values(ascending=False), removed

vif_removed, final_rows = [], []
for pos in POSITIONS:
    sub = df[df[POS_COL] == pos]
    feats, final_v, removed = vif_filter(sub, step3[pos], pos)
    vif_removed += removed
    print(f"\n[{pos}] VIF 전 {len(step3[pos])} → 후 {len(feats)} (−{len(removed)})")
    print("최종 VIF 상위 10\n", final_v.head(10).round(2).to_string())
    over = final_v[final_v > VIF_TH]
    if len(over):
        print("보호 변수 중 VIF>10:", over.round(1).to_dict())

    sub[META + feats].to_csv(OUT_DIR + f"step4_{pos}_VIF_FILTERED.csv", index=False, encoding="utf-8-sig")
    final_v.rename("VIF").to_csv(OUT_DIR + f"step4_{pos}_final_vif.csv", encoding="utf-8-sig")
    final_rows.append([pos, len(sub), len(FEATURES), len(step3[pos]), len(feats)])

pd.DataFrame(vif_removed, columns=["pos_group", "variable", "VIF_at_removal"]) \
  .to_csv(OUT_DIR + "step4_vif_removed.csv", index=False, encoding="utf-8-sig")
final = pd.DataFrame(final_rows, columns=["pos_group", "rows", "features_start",
                                          "after_corr_filter", "after_vif"])
final.to_csv(OUT_DIR + "SUMMARY.csv", index=False, encoding="utf-8-sig")
print("\n", final.to_string(index=False))
print("\n저장 폴더:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)
