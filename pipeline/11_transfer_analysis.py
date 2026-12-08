# 11. 이적생 분석: 같은 선수의 연속 두 시즌을 비교해 구단이 바뀌었을 때 연봉 변화를 본다
# 실행 전: from google.colab import drive; drive.mount('/content/drive')

# ===== [셀 1] 설정 + 데이터 로드 =====
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")

BASE    = "/content/drive/MyDrive/"
IN_PATH = BASE + "eda_v3/step1_NO_TEAM_ID.csv"
OUT_DIR = BASE + "transfer_analysis/"
os.makedirs(OUT_DIR, exist_ok=True)

SEASONS = ["2023-2024", "2024-2025", "2025-2026"]
UP_TH = 1.25            # 새 구단가치 / 이전 구단가치 ≥ 1.25 → 상향 이적, ≤ 1/1.25 → 하향 이적
SEED = 42

# 경기력 지표 (각 행의 스탯은 '연봉 시즌 직전 시즌' 기록)
PERF_CANDIDATES = {
    "minutes":   "tm_minutes_played",
    "ga90":      "stat_Per 90 Minutes_G+A",
    "xgxa90":    "stat_Per 90 Minutes_npxG+xAG",
    "team_pm90": "stat_Team Success_+/-90",
}

df = pd.read_csv(IN_PATH, low_memory=False)
PERF = {k: v for k, v in PERF_CANDIDATES.items() if v in df.columns}
print("데이터:", df.shape, "| 사용 경기력 지표:", list(PERF.values()))

# ===== [셀 2] 시즌 중 이적 중복 제외 + 같은 선수의 연속 두 시즌 짝짓기 =====
df["player_key"] = df["player_name"].astype(str) + "_" + df["date_of_birth"].astype(str)

# 같은 시즌에 같은 선수가 두 줄 = 시즌 중 이적 (연봉은 팀별 2줄, TM 구단은 1개로 붙음)
# → 어느 연봉이 어느 구단 것인지 알 수 없으므로 여기서는 제외하고, 셀 7~9에서 원본으로 따로 분석
dup_mask = df.duplicated(["player_key", "season"], keep=False)
print("시즌 중 이적으로 제외:", df.loc[dup_mask, "player_name"].unique().tolist(), f"({dup_mask.sum()}행)")
df = df[~dup_mask].copy()

df["season_idx"] = df["season"].map({s: i for i, s in enumerate(SEASONS)})
df = df.sort_values(["player_key", "season_idx"])

cols = ["player_key", "player_name", "pos_group", "season", "season_idx", "club_name", "league",
        "age_at_season_start", "annual_wage_eur", "club_market_value_in_eur", "is_transferred"] + list(PERF.values())
cols = [c for c in cols if c in df.columns]
prev = df[cols].copy()
prev["season_idx"] += 1
pairs = df[cols].merge(prev, on=["player_key", "season_idx"], suffixes=("", "_prev"))
print("연속 두 시즌 짝:", len(pairs), "쌍 /", pairs["player_key"].nunique(), "명")

# 변화량
pairs["d_log_wage"] = np.log(pairs["annual_wage_eur"]) - np.log(pairs["annual_wage_eur_prev"])
pairs["d_log_club"] = np.log(pairs["club_market_value_in_eur"]) - np.log(pairs["club_market_value_in_eur_prev"])
for k, c in PERF.items():
    pairs[f"d_{k}"] = pairs[c] - pairs[f"{c}_prev"]

# 이적 정의: 두 시즌 소속 구단이 다르면 이적 → 구단가치 변화로 방향 분류
pairs["moved"] = pairs["club_name"] != pairs["club_name_prev"]
ratio = pairs["club_market_value_in_eur"] / pairs["club_market_value_in_eur_prev"]
pairs["group"] = np.select(
    [~pairs["moved"], ratio >= UP_TH, ratio <= 1 / UP_TH],
    ["stay", "up", "down"], default="lateral")
ORDER = ["down", "lateral", "stay", "up"]
LABEL = {"down": "Down transfer", "lateral": "Lateral transfer", "stay": "Stayed", "up": "Up transfer"}

# 직접 만든 is_transferred 와 '구단 변경' 정의 비교
print("\n[is_transferred vs 구단 변경]\n", pd.crosstab(pairs["is_transferred"], pairs["moved"], margins=True))

pairs.to_csv(OUT_DIR + "transfer_pairs.csv", index=False, encoding="utf-8-sig")

# ===== [셀 3] 그룹별 연봉 변화 비교 (+ 부트스트랩 95% 신뢰구간) =====
rng = np.random.default_rng(SEED)
def boot_ci(x, n=2000):
    x = np.asarray(x.dropna())
    if len(x) < 5:
        return np.nan, np.nan
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

rows = []
for g in ORDER:
    s = pairs[pairs["group"] == g]
    lo, hi = boot_ci(s["d_log_wage"])
    row = {"group": g, "n": len(s),
           "mean_d_log_wage": s["d_log_wage"].mean(), "ci_low": lo, "ci_high": hi,
           "median_wage_ratio": np.exp(s["d_log_wage"].median()),
           "mean_wage_ratio": np.exp(s["d_log_wage"].mean()),
           "mean_club_value_ratio": np.exp(s["d_log_club"].mean())}
    for k in PERF:
        row[f"mean_d_{k}"] = s[f"d_{k}"].mean()
    rows.append(row)
group_tbl = pd.DataFrame(rows)
group_tbl.to_csv(OUT_DIR + "group_summary.csv", index=False, encoding="utf-8-sig")
print("[그룹별 변화] wage_ratio = 다음 시즌 연봉 / 이전 시즌 연봉")
print(group_tbl.round(3).to_string(index=False))

# is_transferred 가 EDA에서 사라진 이유 확인: 이적 전체 평균 vs 방향별
moved = pairs[pairs["moved"]]
print(f"\n이적 전체 평균 연봉 변화: x{np.exp(moved['d_log_wage'].mean()):.2f}  (n={len(moved)})")
print("→ 방향별:", {g: round(float(np.exp(pairs.loc[pairs.group == g, 'd_log_wage'].mean())), 2)
                  for g in ["up", "lateral", "down"]})

# ===== [셀 4] 1차 차분 회귀 (같은 선수의 변화량끼리 비교 → 선수 고유 특성 상쇄) =====
perf_terms = " + ".join(f"d_{k}" for k in PERF)
reg_data = pairs.replace([np.inf, -np.inf], np.nan).dropna(
    subset=["d_log_wage", "d_log_club"] + [f"d_{k}" for k in PERF])

models = {
    "M1_movers_club_only": ("d_log_wage ~ d_log_club", reg_data[reg_data["moved"]]),
    "M2_movers_with_perf": (f"d_log_wage ~ d_log_club + {perf_terms} + C(pos_group)", reg_data[reg_data["moved"]]),
    "M3_all_with_perf":    (f"d_log_wage ~ d_log_club * moved + {perf_terms} + C(pos_group)", reg_data),
}
coef_rows = []
for name, (formula, data) in models.items():
    fit = smf.ols(formula, data=data).fit(cov_type="HC1")
    with open(OUT_DIR + f"{name}_summary.txt", "w") as f:
        f.write(fit.summary().as_text())
    for term in fit.params.index:
        coef_rows.append([name, len(data), term, fit.params[term], fit.bse[term], fit.pvalues[term], fit.rsquared])
    print(f"\n[{name}] n={len(data)}, R²={fit.rsquared:.3f}")
    print(pd.DataFrame({"coef": fit.params, "p": fit.pvalues}).round(4).to_string())
pd.DataFrame(coef_rows, columns=["model", "n", "term", "coef", "se", "p_value", "r2"]).to_csv(
    OUT_DIR + "first_difference_regression.csv", index=False, encoding="utf-8-sig")

# 선수 간 비교(횡단면) vs 같은 선수 내 비교(1차 차분)의 구단가치 효과
cs = smf.ols("np.log(annual_wage_eur) ~ np.log(club_market_value_in_eur) + age_at_season_start + C(pos_group)",
             data=df).fit(cov_type="HC1")
fd = smf.ols(models["M2_movers_with_perf"][0], data=models["M2_movers_with_perf"][1]).fit(cov_type="HC1")
elastic = pd.DataFrame({
    "design": ["cross-section (between players)", "first difference, movers (within player)"],
    "club_value_elasticity": [cs.params["np.log(club_market_value_in_eur)"], fd.params["d_log_club"]],
    "p_value": [cs.pvalues["np.log(club_market_value_in_eur)"], fd.pvalues["d_log_club"]]})
elastic.to_csv(OUT_DIR + "elasticity_compare.csv", index=False, encoding="utf-8-sig")
print("\n[구단가치 탄력성 비교]\n", elastic.round(4).to_string(index=False))

# ===== [셀 5] 그래프 =====
COL = {"down": "#C4524A", "lateral": "#8C8C8C", "stay": "#BBBBBB", "up": "#2F6FB0"}

# (1) 그룹별 평균 연봉 변화 + 95% CI
fig, ax = plt.subplots(figsize=(7, 4))
g = group_tbl.set_index("group").loc[ORDER]
ratio_mean = np.exp(g["mean_d_log_wage"])
err = [ratio_mean - np.exp(g["ci_low"]), np.exp(g["ci_high"]) - ratio_mean]
ax.bar([LABEL[x] for x in ORDER], ratio_mean, color=[COL[x] for x in ORDER], yerr=err, capsize=4)
ax.axhline(1, color="#555555", lw=1, ls="--")
for i, (v, n) in enumerate(zip(ratio_mean, g["n"])):
    ax.text(i, v + 0.03, f"x{v:.2f}\n(n={n})", ha="center", fontsize=8)
ax.set_ylabel("Next-season wage / previous wage")
ax.set_title("Wage change by transfer type (geometric mean, 95% CI)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT_DIR + "wage_change_by_group.png", dpi=200); plt.show()

# (2) 이적생: 구단가치 변화 vs 연봉 변화
m = reg_data[reg_data["moved"]]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(m["d_log_club"], m["d_log_wage"], s=14, alpha=0.5, c=[COL[x] for x in m["group"]])
xs = np.linspace(m["d_log_club"].min(), m["d_log_club"].max(), 50)
b = smf.ols("d_log_wage ~ d_log_club", data=m).fit().params
ax.plot(xs, b["Intercept"] + b["d_log_club"] * xs, color="#222222", lw=2, label=f"slope = {b['d_log_club']:.2f}")
ax.axhline(0, color="#999999", lw=0.8); ax.axvline(0, color="#999999", lw=0.8)
ax.set_xlabel("Δ log club market value (new club vs old club)")
ax.set_ylabel("Δ log annual wage")
ax.set_title("Transferred players: club value change vs wage change")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT_DIR + "movers_club_vs_wage.png", dpi=200); plt.show()

# (3) 그룹별 경기력 변화 (상향 이적 그룹의 경기력이 특별히 좋아진 게 아닌지 확인)
fig, axes = plt.subplots(1, len(PERF), figsize=(3.2 * len(PERF), 3.6))
axes = np.atleast_1d(axes)
for ax, k in zip(axes, PERF):
    ax.boxplot([pairs.loc[pairs.group == x, f"d_{k}"].dropna() for x in ORDER], labels=ORDER, showfliers=False)
    ax.axhline(0, color="#999999", lw=0.8); ax.set_title(f"Δ {k}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
plt.suptitle("Performance change by group (pre-contract season stats)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR + "perf_change_by_group.png", dpi=200); plt.show()

# ===== [셀 6] 대표 사례: 경기력은 비슷한데 상향 이적으로 연봉이 크게 오른 선수 =====
cases = pairs[(pairs.group == "up") & (pairs["d_xgxa90"].abs() < 0.1)] if "d_xgxa90" in pairs else pairs[pairs.group == "up"]
cases = cases.sort_values("d_log_wage", ascending=False).head(15)
show = ["player_name", "pos_group", "season_prev", "club_name_prev", "season", "club_name",
        "annual_wage_eur_prev", "annual_wage_eur", "club_market_value_in_eur_prev", "club_market_value_in_eur"] + \
       [f"d_{k}" for k in PERF]
show = [c for c in show if c in cases.columns]
cases[show].to_csv(OUT_DIR + "example_up_transfers.csv", index=False, encoding="utf-8-sig")
print(cases[show].round(2).to_string(index=False))

