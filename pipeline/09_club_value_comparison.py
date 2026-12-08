# 09. 구단가치 비교: 구단가치 포함 / 제외 / 잔차 모델

# =====================================================================
# 비교 분석 : 구단 시장가치 포함 vs 제외 vs 잔차 모델
#  A. FULL      : 기존 v3 (구단가치 + 나이 + 스탯)
#  B. NO_CLUB   : 구단가치만 제외 → 스탯이 구단가치 역할을 얼마나 대신하는지
#  C. RESIDUAL  : 연봉을 (구단가치+나이)로 먼저 설명하고, 남은 부분(잔차)을 스탯으로 설명
#                 → "같은 팀 수준·같은 나이라면 스탯이 연봉 차이를 얼마나 만드는가"
# 입력 : MyDrive/eda_v3/step4_{FW,MF,DF}_VIF_FILTERED.csv
# 출력 : MyDrive/model_v3_compare/
# =====================================================================

# ===== [셀 0] 설정 =====
# !pip -q install xgboost shap

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")

BASE    = "/content/drive/MyDrive/"
IN_DIR  = BASE + "eda_v3/"
OUT_DIR = BASE + "model_v3_compare/"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET, POSITIONS, SEED = "log_annual_wage_eur", ["FW", "MF", "DF"], 42
CLUB, AGE = "club_market_value_in_eur", "age_at_season_start"

HYPO_VARS = {
    "FW": ["tm_minutes_played", "stat_Performance_Gls", "stat_Expected_xG", "stat_Performance_Ast",
           "stat_KP_", "stat_Standard_SoT%", "stat_Take-Ons_Succ%"],
    "MF": ["tm_minutes_played", "stat_Total_Cmp%", "stat_KP_", "stat_Progression_PrgP", "stat_Carries_PrgC"],
    "DF": ["tm_minutes_played", "stat_Aerial Duels_Won%", "stat_Int_", "stat_Challenges_Tkl%",
           "stat_Performance_CrdY", "stat_Performance_CrdR"],
}

def xgb():
    return XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                        n_jobs=-1, random_state=SEED)

def load_pos(pos):
    df = pd.read_csv(IN_DIR + f"step4_{pos}_VIF_FILTERED.csv", low_memory=False)
    feats = pd.read_csv(IN_DIR + f"step4_{pos}_final_vif.csv", index_col=0).index.tolist()
    groups = (df["player_name"].astype(str) + "_" + df["date_of_birth"].astype(str)).values
    return df, df[feats].astype(float), df[TARGET].astype(float), groups, feats

def shap_rank(model, X):
    sv = shap.TreeExplainer(model)(X)
    vals = pd.DataFrame(sv.values, columns=X.columns)
    mean_abs = vals.abs().mean()
    direc = pd.Series({c: np.sign(np.corrcoef(X[c], vals[c])[0, 1]) if X[c].std() > 0 else 0
                       for c in X.columns})
    t = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs.values,
                      "direction": np.where(direc.values > 0, "+", "-")})
    t = t.sort_values("mean_abs_shap", ascending=False)
    t["rank"] = range(1, len(t) + 1)
    return t, sv


# ===== [셀 1] A / B / C 학습 + 평가 =====
perf, shap_tabs, sv_store = [], [], {}

for pos in POSITIONS:
    df, X, y, groups, feats = load_pos(pos)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, groups))
    gkf = GroupKFold(n_splits=5)

    variants = {
        "A_FULL":    feats,
        "B_NO_CLUB": [f for f in feats if f != CLUB],
    }
    for name, cols in variants.items():
        m = xgb().fit(X.iloc[tr][cols], y.iloc[tr])
        p = m.predict(X.iloc[te][cols])
        cv = cross_val_score(xgb(), X[cols], y, groups=groups, cv=gkf, scoring="r2")
        perf.append([pos, name, "log wage", len(cols), r2_score(y.iloc[te], p),
                     np.sqrt(mean_squared_error(y.iloc[te], p)), mean_absolute_error(y.iloc[te], p),
                     cv.mean(), cv.std()])
        t, sv = shap_rank(m, X[cols]); t.insert(0, "variant", name); t.insert(0, "pos_group", pos)
        shap_tabs.append(t); sv_store[(pos, name)] = sv

    # C. 잔차 모델: 1단계 OLS(구단가치 log + 나이 + 나이²) → 2단계 XGB(스탯만)로 잔차 예측
    def base_X(d):
        return pd.DataFrame({"log_club": np.log1p(d[CLUB]), "age": d[AGE], "age2": d[AGE] ** 2})
    stat_cols = [f for f in feats if f not in (CLUB, AGE)]

    base = LinearRegression().fit(base_X(X.iloc[tr]), y.iloc[tr])
    base_r2 = r2_score(y.iloc[te], base.predict(base_X(X.iloc[te])))
    resid = y - base.predict(base_X(X))                       # train에서 학습한 1단계로 전체 잔차 계산
    m = xgb().fit(X.iloc[tr][stat_cols], resid.iloc[tr])
    p = m.predict(X.iloc[te][stat_cols])
    cv = cross_val_score(xgb(), X[stat_cols], resid, groups=groups, cv=gkf, scoring="r2")
    perf.append([pos, "C0_BASE(club+age)", "log wage", 3, base_r2, np.nan, np.nan, np.nan, np.nan])
    perf.append([pos, "C_RESIDUAL(stats)", "residual", len(stat_cols), r2_score(resid.iloc[te], p),
                 np.sqrt(mean_squared_error(resid.iloc[te], p)), mean_absolute_error(resid.iloc[te], p),
                 cv.mean(), cv.std()])
    # 1단계 + 2단계 합친 최종 예측력
    p_total = base.predict(base_X(X.iloc[te])) + p
    perf.append([pos, "C_TOTAL(base+resid)", "log wage", len(stat_cols) + 3, r2_score(y.iloc[te], p_total),
                 np.sqrt(mean_squared_error(y.iloc[te], p_total)), mean_absolute_error(y.iloc[te], p_total),
                 np.nan, np.nan])
    t, sv = shap_rank(m, X[stat_cols]); t.insert(0, "variant", "C_RESIDUAL"); t.insert(0, "pos_group", pos)
    shap_tabs.append(t); sv_store[(pos, "C_RESIDUAL")] = sv

perf = pd.DataFrame(perf, columns=["pos_group", "variant", "target", "n_features", "test_R2",
                                   "test_RMSE", "test_MAE", "cv_R2_mean", "cv_R2_std"])
perf.to_csv(OUT_DIR + "compare_performance.csv", index=False, encoding="utf-8-sig")
shap_all = pd.concat(shap_tabs)
shap_all.to_csv(OUT_DIR + "compare_shap_all.csv", index=False, encoding="utf-8-sig")
print(perf.round(4).to_string(index=False))


# ===== [셀 2] SHAP 순위 비교표 (TOP10 + 가설 변수) =====
rank_wide = shap_all.pivot_table(index=["pos_group", "feature"], columns="variant",
                                 values="rank").reset_index()
rank_wide.columns.name = None
rank_wide.to_csv(OUT_DIR + "compare_shap_rank_wide.csv", index=False, encoding="utf-8-sig")

for pos in POSITIONS:
    print(f"\n[{pos}] SHAP TOP10 비교")
    tops = {v: shap_all.query("pos_group == @pos and variant == @v").head(10)["feature"].tolist()
            for v in ["A_FULL", "B_NO_CLUB", "C_RESIDUAL"]}
    print(pd.DataFrame(tops, index=range(1, 11)).to_string())
    pd.DataFrame(tops, index=range(1, 11)).to_csv(OUT_DIR + f"{pos}_top10_compare.csv", encoding="utf-8-sig")

hypo = []
for pos in POSITIONS:
    for v in HYPO_VARS[pos]:
        row = {"pos_group": pos, "feature": v}
        for var in ["A_FULL", "B_NO_CLUB", "C_RESIDUAL"]:
            r = shap_all.query("pos_group == @pos and variant == @var and feature == @v")
            row[f"{var}_rank"] = int(r["rank"].iloc[0]) if len(r) else None
            row[f"{var}_dir"] = r["direction"].iloc[0] if len(r) else None
        hypo.append(row)
hypo = pd.DataFrame(hypo)
hypo.to_csv(OUT_DIR + "compare_hypothesis_ranks.csv", index=False, encoding="utf-8-sig")
print("\n가설 변수 SHAP 순위 변화\n", hypo.to_string(index=False))


# ===== [셀 3] 그래프: 성능 비교 + B/C SHAP bar =====
p = perf[perf["variant"].isin(["A_FULL", "B_NO_CLUB", "C0_BASE(club+age)", "C_TOTAL(base+resid)"])]
labels = {"A_FULL": "A: full", "B_NO_CLUB": "B: no club value",
          "C0_BASE(club+age)": "C0: club+age only", "C_TOTAL(base+resid)": "C: club+age + stats(resid)"}
colors = ["#2F6FB0", "#E07B39", "#8C8C8C", "#3A9E6F"]
fig, ax = plt.subplots(figsize=(9, 4.5))
w = 0.2
for i, (v, c) in enumerate(zip(labels, colors)):
    vals = [p.query("pos_group == @pos and variant == @v")["test_R2"].iloc[0] for pos in POSITIONS]
    bars = ax.bar(np.arange(3) + (i - 1.5) * w, vals, w - 0.02, label=labels[v], color=c)
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(POSITIONS); ax.set_ylabel("Test R² (log wage)")
ax.set_ylim(0, 0.85); ax.legend(frameon=False, fontsize=8, ncol=2)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25)
ax.set_title("Model comparison: with vs without club market value")
plt.tight_layout(); plt.savefig(OUT_DIR + "compare_performance.png", dpi=200); plt.show()

for pos in POSITIONS:
    for var in ["B_NO_CLUB", "C_RESIDUAL"]:
        plt.figure()
        shap.plots.bar(sv_store[(pos, var)], max_display=10, show=False)
        plt.title(f"{pos} — SHAP top10 ({var})"); plt.tight_layout()
        plt.savefig(OUT_DIR + f"{pos}_shap_bar_{var}.png", dpi=200, bbox_inches="tight"); plt.show()

print("\n저장 폴더:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)
