# 10. 가성비 랭킹 · 이강인 vs 김민재 케이스 스터디

# =====================================================================
# 포트폴리오 분석 : ① 가성비 / 고평가 선수 랭킹  ② 이강인 vs 김민재 케이스 스터디
# 입력 : MyDrive/eda_v3/step4_{FW,MF,DF}_VIF_FILTERED.csv
# 출력 : MyDrive/portfolio_v1/
# =====================================================================

# ===== [셀 0] 설정 =====
# !pip -q install xgboost shap unidecode

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from unidecode import unidecode
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")

BASE    = "/content/drive/MyDrive/"
IN_DIR  = BASE + "eda_v3/"
OUT_DIR = BASE + "portfolio_v1/"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET, POSITIONS, SEED = "log_annual_wage_eur", ["FW", "MF", "DF"], 42
CLUB, AGE = "club_market_value_in_eur", "age_at_season_start"
TOP_N = 20
MIN_MINUTES = 900          # 랭킹에는 출전 900분 이상만 (표본이 너무 작은 선수 제외)

# 케이스 스터디 대상 (이름 토큰이 모두 포함되면 매칭, 악센트·대소문자 무시)
CASE_PLAYERS = {"Lee Kang-in": ["kang", "in", "lee"], "Kim Min-jae": ["min", "jae", "kim"]}

def xgb():
    return XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                        n_jobs=-1, random_state=SEED)

def eur(x):
    return f"€{x/1e6:.1f}M"


# ===== [셀 1] 포지션별 OOF 예측 (모든 선수가 '학습에 안 쓰인 모델'로 예측됨) =====
#  - FULL    : 구단가치+나이+스탯 → "비슷한 팀·나이·스탯 선수들 대비" 적정 연봉
#  - NO_CLUB : 구단가치 제외      → "경기력(스탯)과 나이만 봤을 때" 적정 연봉 (스카우팅 관점)
all_rows, models, data = [], {}, {}

for pos in POSITIONS:
    df = pd.read_csv(IN_DIR + f"step4_{pos}_VIF_FILTERED.csv", low_memory=False)
    feats = pd.read_csv(IN_DIR + f"step4_{pos}_final_vif.csv", index_col=0).index.tolist()
    X, y = df[feats].astype(float), df[TARGET].astype(float)
    groups = (df["player_name"].astype(str) + "_" + df["date_of_birth"].astype(str)).values

    out = df[[c for c in ["season", "player_name", "date_of_birth", "nationality", "position",
                          "sub_position", "club_name", "league", AGE, "tm_minutes_played",
                          CLUB, "annual_wage_eur"] if c in df.columns]].copy()
    out.insert(0, "pos_group", pos)

    for variant, cols in {"FULL": feats, "NO_CLUB": [f for f in feats if f != CLUB]}.items():
        oof = np.zeros(len(X))
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            oof[te] = xgb().fit(X.iloc[tr][cols], y.iloc[tr]).predict(X.iloc[te][cols])
        out[f"pred_wage_{variant}"] = np.expm1(oof)
        out[f"log_resid_{variant}"] = y.values - oof                  # 음수 = 예측보다 적게 받음
        out[f"value_ratio_{variant}"] = np.expm1(oof) / out["annual_wage_eur"]   # >1 = 가성비
        models[(pos, variant)] = xgb().fit(X[cols], y)                 # 해석용: 전체 데이터로 학습
    data[pos] = (df, X, y, feats)
    all_rows.append(out)
    print(f"[{pos}] OOF 예측 완료 (n={len(X)})")

pred = pd.concat(all_rows, ignore_index=True)
pred.to_csv(OUT_DIR + "all_players_predicted_wage.csv", index=False, encoding="utf-8-sig")


# ===== [셀 2] 가성비 / 고평가 랭킹 =====
LATEST = sorted(pred["season"].dropna().unique())[-1]
base = pred[(pred["season"] == LATEST) & (pred["tm_minutes_played"] >= MIN_MINUTES)]
print(f"랭킹 기준 시즌: {LATEST}, 출전 {MIN_MINUTES}분 이상 {len(base)}명")

show_cols = ["pos_group", "player_name", "club_name", "league", AGE, "tm_minutes_played",
             "annual_wage_eur", "pred_wage_FULL", "value_ratio_FULL",
             "pred_wage_NO_CLUB", "value_ratio_NO_CLUB"]
show_cols = [c for c in show_cols if c in base.columns]

for variant, label in [("FULL", "same_club_tier"), ("NO_CLUB", "performance_based")]:
    for pos in POSITIONS + ["ALL"]:
        b = base if pos == "ALL" else base[base["pos_group"] == pos]
        under = b.sort_values(f"log_resid_{variant}").head(TOP_N)[show_cols]            # 가성비
        over  = b.sort_values(f"log_resid_{variant}", ascending=False).head(TOP_N)[show_cols]  # 고평가
        under.to_csv(OUT_DIR + f"rank_{label}_{pos}_UNDERPAID_top{TOP_N}.csv", index=False, encoding="utf-8-sig")
        over.to_csv(OUT_DIR + f"rank_{label}_{pos}_OVERPAID_top{TOP_N}.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== [{variant}] 가성비 TOP10 (전체 포지션, {LATEST}) ===")
    t = base.sort_values(f"log_resid_{variant}").head(10)
    print(t[["pos_group", "player_name", "club_name", AGE, "annual_wage_eur", f"pred_wage_{variant}",
             f"value_ratio_{variant}"]].round(2).to_string(index=False))

# 그래프: 포지션별 가성비 TOP15 (경기력 기준 NO_CLUB)
for pos in POSITIONS:
    t = base[base["pos_group"] == pos].sort_values("log_resid_NO_CLUB").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    yy = np.arange(len(t))
    ax.hlines(yy, t["annual_wage_eur"] / 1e6, t["pred_wage_NO_CLUB"] / 1e6, color="#BBBBBB", lw=2)
    ax.scatter(t["annual_wage_eur"] / 1e6, yy, color="#E07B39", s=45, label="Actual wage", zorder=3)
    ax.scatter(t["pred_wage_NO_CLUB"] / 1e6, yy, color="#2F6FB0", s=45, label="Predicted (performance-based)", zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels([f"{n} ({c})" for n, c in zip(t["player_name"], t["club_name"])], fontsize=8)
    ax.set_xlabel("Annual wage (M EUR)"); ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"{pos} — Most underpaid vs performance ({LATEST}, ≥{MIN_MINUTES} min)")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", alpha=0.25)
    plt.tight_layout(); plt.savefig(OUT_DIR + f"rank_{pos}_underpaid_top15.png", dpi=200); plt.show()

# 그래프: 실제 vs 예측 산점도 (전체, FULL)
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(pred["pred_wage_FULL"], pred["annual_wage_eur"], s=6, alpha=0.3, color="#2F6FB0")
lim = [pred[["pred_wage_FULL", "annual_wage_eur"]].min().min(), pred[["pred_wage_FULL", "annual_wage_eur"]].max().max()]
ax.plot(lim, lim, color="#8C8C8C", lw=1, ls="--")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Predicted wage (EUR, out-of-fold)"); ax.set_ylabel("Actual wage (EUR)")
ax.set_title("Actual vs predicted wage (all players)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT_DIR + "actual_vs_predicted_all.png", dpi=200); plt.show()


# ===== [셀 3] 케이스 스터디 : 선수 찾기 =====
def norm(s):
    return unidecode(str(s)).lower().replace("-", " ")

case_rows = {}
for label, tokens in CASE_PLAYERS.items():
    hit = pred[pred["player_name"].map(lambda n: all(t in norm(n).split() or t in norm(n) for t in tokens))]
    if hit.empty:
        print(f"{label}: 데이터에 없음 (450분 미만 또는 매칭 실패). 이름 후보 확인:")
        print(pred[pred["player_name"].map(lambda n: tokens[-1] in norm(n).split())]["player_name"].unique()[:20])
        continue
    case_rows[label] = hit.sort_values("season")
    print(f"\n[{label}]")
    print(hit[["season", "pos_group", "player_name", "club_name", AGE, "tm_minutes_played",
               "annual_wage_eur", "pred_wage_FULL", "pred_wage_NO_CLUB"]].round(1).to_string(index=False))

pd.concat(case_rows.values()).to_csv(OUT_DIR + "case_study_rows.csv", index=False, encoding="utf-8-sig")


# ===== [셀 4] 케이스 스터디 : SHAP waterfall (선수별 연봉 분해) =====
def explain_row(row, variant="FULL"):
    pos = row["pos_group"]
    df, X, y, feats = data[pos]
    cols = feats if variant == "FULL" else [f for f in feats if f != CLUB]
    idx = df.index[(df["player_name"] == row["player_name"]) & (df["season"] == row["season"])][0]
    model = models[(pos, variant)]
    sv = shap.TreeExplainer(model)(X.loc[[idx], cols])
    contrib = pd.Series(sv.values[0], index=cols).sort_values(key=np.abs, ascending=False)
    return sv, contrib, float(sv.base_values[0])

contrib_tables = []
for label, rows in case_rows.items():
    for _, row in rows.iterrows():
        sv, contrib, base_val = explain_row(row)
        tag = f"{label.replace(' ', '_')}_{row['season']}"
        plt.figure()
        shap.plots.waterfall(sv[0], max_display=12, show=False)
        plt.title(f"{label} {row['season']} ({row['club_name']}) — actual {eur(row['annual_wage_eur'])}, "
                  f"predicted {eur(row['pred_wage_FULL'])}", fontsize=9)
        plt.savefig(OUT_DIR + f"case_waterfall_{tag}.png", dpi=200, bbox_inches="tight"); plt.show()

        t = contrib.head(10).rename("shap_log").to_frame()
        t["wage_multiplier"] = np.exp(t["shap_log"])      # 해당 변수가 연봉을 몇 배로 만들었는지
        t.insert(0, "season", row["season"]); t.insert(0, "player", label)
        t["base_wage_eur"] = np.expm1(base_val)
        contrib_tables.append(t.reset_index().rename(columns={"index": "feature"}))

contrib_df = pd.concat(contrib_tables)
contrib_df.to_csv(OUT_DIR + "case_shap_contributions.csv", index=False, encoding="utf-8-sig")
print(contrib_df.round(3).to_string(index=False))


# ===== [셀 5] 케이스 스터디 : What-if (이강인이 김민재의 나이·구단이었다면?) =====
if len(case_rows) == 2:
    lee = case_rows["Lee Kang-in"].iloc[-1]; kim = case_rows["Kim Min-jae"].iloc[-1]
    pos = lee["pos_group"]; df, X, y, feats = data[pos]
    idx = df.index[(df["player_name"] == lee["player_name"]) & (df["season"] == lee["season"])][0]
    base_x = X.loc[[idx], feats].copy()
    model = models[(pos, "FULL")]

    scen = {"actual (Lee as is)": {},
            "Kim's age": {AGE: kim[AGE]},
            "Kim's club value": {CLUB: kim[CLUB]},
            "Kim's age + club value": {AGE: kim[AGE], CLUB: kim[CLUB]}}
    rows = []
    for name, change in scen.items():
        x = base_x.copy()
        for k, v in change.items():
            x[k] = v
        rows.append([name, float(np.expm1(model.predict(x))[0])])
    whatif = pd.DataFrame(rows, columns=["scenario", "predicted_wage_eur"])
    whatif["vs_actual_pred"] = whatif["predicted_wage_eur"] / whatif["predicted_wage_eur"].iloc[0]
    whatif.to_csv(OUT_DIR + "case_whatif_lee.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame({
        "": ["season", "position group", "club", "age", "club market value", "minutes",
             "actual wage", "predicted wage (FULL)", "predicted wage (performance-based)"],
        "Lee Kang-in": [lee["season"], lee["pos_group"], lee["club_name"], round(lee[AGE], 1), eur(lee[CLUB]),
                        int(lee["tm_minutes_played"]), eur(lee["annual_wage_eur"]),
                        eur(lee["pred_wage_FULL"]), eur(lee["pred_wage_NO_CLUB"])],
        "Kim Min-jae": [kim["season"], kim["pos_group"], kim["club_name"], round(kim[AGE], 1), eur(kim[CLUB]),
                        int(kim["tm_minutes_played"]), eur(kim["annual_wage_eur"]),
                        eur(kim["pred_wage_FULL"]), eur(kim["pred_wage_NO_CLUB"])]})
    summary.to_csv(OUT_DIR + "case_summary_lee_vs_kim.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False)); print(); print(whatif.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(whatif["scenario"][::-1], whatif["predicted_wage_eur"][::-1] / 1e6, color="#2F6FB0")
    ax.axvline(kim["annual_wage_eur"] / 1e6, color="#E07B39", ls="--", lw=1.5, label=f"Kim actual {eur(kim['annual_wage_eur'])}")
    for i, v in enumerate(whatif["predicted_wage_eur"][::-1] / 1e6):
        ax.text(v, i, f" {v:.1f}M", va="center", fontsize=8)
    ax.set_xlabel("Predicted annual wage for Lee (M EUR)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("What if Lee Kang-in had Kim Min-jae's age / club?")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT_DIR + "case_whatif_lee.png", dpi=200); plt.show()

print("\n저장 폴더:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)
