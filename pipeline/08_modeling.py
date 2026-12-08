# 08. 모델링 · 해석: 포지션별 OLS / Random Forest / XGBoost, 선수 단위 분할, SHAP, PDP, 가설 검증표

# =====================================================================
# 모델링 v3 : 포지션별 OLS / Random Forest / XGBoost + 5-fold CV + SHAP + PDP
# 입력 : MyDrive/eda_v3/step4_{FW,MF,DF}_VIF_FILTERED.csv
# 출력 : MyDrive/model_v3/ 에 전부 파일로 저장
# =====================================================================

# ===== [셀 0] 설치 & 설정 =====
# !pip -q install xgboost shap

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import shap
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import PartialDependenceDisplay
warnings.filterwarnings("ignore")

BASE    = "/content/drive/MyDrive/"
IN_DIR  = BASE + "eda_v3/"
OUT_DIR = BASE + "model_v3/"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET    = "log_annual_wage_eur"
POSITIONS = ["FW", "MF", "DF"]
SEED      = 42

# 가설 검증용 변수 (결과 표에서 따로 확인)
HYPO_VARS = {
    "COMMON": ["age_at_season_start", "tm_minutes_played", "club_market_value_in_eur"],
    "FW": ["stat_Performance_Gls", "stat_Expected_xG", "stat_Performance_Ast", "stat_KP_",
           "stat_Standard_SoT%", "stat_Take-Ons_Succ%"],
    "MF": ["stat_Total_Cmp%", "stat_KP_", "stat_Progression_PrgP", "stat_Carries_PrgC"],
    "DF": ["stat_Aerial Duels_Won%", "stat_Int_", "stat_Challenges_Tkl%",
           "stat_Performance_CrdY", "stat_Performance_CrdR"],
}

def make_models():
    return {
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=3,
                                               max_features=0.5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                                reg_lambda=1.0, n_jobs=-1, random_state=SEED),
    }

def load_pos(pos):
    df = pd.read_csv(IN_DIR + f"step4_{pos}_VIF_FILTERED.csv", low_memory=False)
    feats = pd.read_csv(IN_DIR + f"step4_{pos}_final_vif.csv", index_col=0).index.tolist()  # VIF 최종 변수
    X = df[feats].astype(float)
    y = df[TARGET].astype(float)
    # 같은 선수가 여러 시즌에 나오므로 선수 단위로 train/test를 나눔(데이터 누수 방지)
    groups = (df["player_name"].astype(str) + "_" + df["date_of_birth"].astype(str)).values
    return df, X, y, groups, feats

def metrics(y_true, y_pred):
    return {"R2": r2_score(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "MAE": mean_absolute_error(y_true, y_pred)}


# ===== [셀 1] 모델 학습 + 평가 (test + 5-fold GroupKFold CV) =====
results, preds_all, fitted = [], [], {}

for pos in POSITIONS:
    df, X, y, groups, feats = load_pos(pos)
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                          .split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    print(f"\n[{pos}] n={len(X)}  피처={len(feats)}  train={len(X_tr)}  test={len(X_te)}")

    for name, model in make_models().items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        m = metrics(y_te, pred)

        cv = cross_validate(make_models()[name], X, y, groups=groups, cv=GroupKFold(n_splits=5),
                            scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"))
        row = {"pos_group": pos, "model": name, "n_features": len(feats),
               "test_R2": m["R2"], "test_RMSE": m["RMSE"], "test_MAE": m["MAE"],
               "cv_R2_mean": cv["test_r2"].mean(), "cv_R2_std": cv["test_r2"].std(),
               "cv_RMSE_mean": -cv["test_neg_root_mean_squared_error"].mean(),
               "cv_RMSE_std": cv["test_neg_root_mean_squared_error"].std(),
               "cv_MAE_mean": -cv["test_neg_mean_absolute_error"].mean(),
               "cv_MAE_std": cv["test_neg_mean_absolute_error"].std()}
        results.append(row)
        print(f"  {name:13s} test R2={m['R2']:.4f} RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f} | "
              f"CV R2={row['cv_R2_mean']:.4f}±{row['cv_R2_std']:.4f}")

        preds_all.append(pd.DataFrame({
            "pos_group": pos, "model": name,
            "player_name": df["player_name"].iloc[te_idx].values,
            "season": df["season"].iloc[te_idx].values,
            "club_name": df["club_name"].iloc[te_idx].values,
            "y_true_log": y_te.values, "y_pred_log": pred,
            "wage_true_eur": np.expm1(y_te.values), "wage_pred_eur": np.expm1(pred)}))
        fitted[(pos, name)] = model
    fitted[(pos, "data")] = (X, y, X_tr, X_te, y_tr, y_te, feats)

results = pd.DataFrame(results)
results.to_csv(OUT_DIR + "modeling_results_by_position.csv", index=False, encoding="utf-8-sig")
pd.concat(preds_all).to_csv(OUT_DIR + "modeling_predictions_test.csv", index=False, encoding="utf-8-sig")
print("\n", results[["pos_group", "model", "test_R2", "test_RMSE", "test_MAE", "cv_R2_mean"]]
      .round(4).to_string(index=False))


# ===== [셀 2] OLS 계수(가설 방향 1차 검증) + RF/XGB 변수 중요도 =====
coef_all, imp_all = [], []
for pos in POSITIONS:
    X, y, X_tr, X_te, y_tr, y_te, feats = fitted[(pos, "data")]

    # OLS: 표준화 계수 + p-value (전체 데이터)
    Xs = (X - X.mean()) / X.std(ddof=0)
    ols = sm.OLS(y, sm.add_constant(Xs)).fit()
    coef = pd.DataFrame({"pos_group": pos, "feature": ols.params.index, "std_coef": ols.params.values,
                         "p_value": ols.pvalues.values}).query("feature != 'const'")
    coef["significant_5pct"] = coef["p_value"] < 0.05
    coef["direction"] = np.where(coef["std_coef"] > 0, "+", "-")
    coef_all.append(coef.sort_values("p_value"))
    with open(OUT_DIR + f"{pos}_OLS_summary.txt", "w") as f:
        f.write(ols.summary().as_text())
    print(f"[{pos}] OLS 전체 R2={ols.rsquared:.3f}, adj R2={ols.rsquared_adj:.3f}")

    for name in ["Random Forest", "XGBoost"]:
        imp = pd.Series(fitted[(pos, name)].feature_importances_, index=feats).sort_values(ascending=False)
        imp_all.append(pd.DataFrame({"pos_group": pos, "model": name, "feature": imp.index,
                                     "importance": imp.values, "rank": range(1, len(imp) + 1)}))

pd.concat(coef_all).to_csv(OUT_DIR + "OLS_coefficients.csv", index=False, encoding="utf-8-sig")
pd.concat(imp_all).to_csv(OUT_DIR + "RF_XGB_feature_importance.csv", index=False, encoding="utf-8-sig")


# ===== [셀 3] SHAP (XGBoost) — beeswarm / bar top10 / 상위 변수 표 =====
shap_all = {}
shap_tables = []
for pos in POSITIONS:
    X, y, X_tr, X_te, y_tr, y_te, feats = fitted[(pos, "data")]
    model = fitted[(pos, "XGBoost")]
    explainer = shap.TreeExplainer(model)
    sv = explainer(X)                       # 전체 데이터 기준 해석
    shap_all[pos] = sv

    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title(f"{pos} — SHAP beeswarm (XGBoost)"); plt.tight_layout()
    plt.savefig(OUT_DIR + f"{pos}_shap_beeswarm.png", dpi=200, bbox_inches="tight"); plt.show()

    plt.figure()
    shap.plots.bar(sv, max_display=10, show=False)
    plt.title(f"{pos} — SHAP mean |value| top 10"); plt.tight_layout()
    plt.savefig(OUT_DIR + f"{pos}_shap_bar_top10.png", dpi=200, bbox_inches="tight"); plt.show()

    vals = pd.DataFrame(sv.values, columns=feats)
    mean_abs = vals.abs().mean()
    # 방향: 변수값이 클수록 SHAP이 커지면 +, 작아지면 −
    direction = pd.Series({c: np.corrcoef(X[c], vals[c])[0, 1] if X[c].std() > 0 else np.nan
                           for c in feats})
    tbl = pd.DataFrame({"pos_group": pos, "feature": feats, "mean_abs_shap": mean_abs.values,
                        "value_shap_corr": direction.values})
    tbl["direction"] = np.where(tbl["value_shap_corr"] > 0, "+", "-")
    tbl = tbl.sort_values("mean_abs_shap", ascending=False)
    tbl["rank"] = range(1, len(tbl) + 1)
    shap_tables.append(tbl)
    tbl.head(10).to_csv(OUT_DIR + f"{pos}_shap_top10.csv", index=False, encoding="utf-8-sig")
    print(f"\n[{pos}] SHAP TOP10\n", tbl.head(10)[["rank", "feature", "mean_abs_shap", "direction"]]
          .round(4).to_string(index=False))

shap_full = pd.concat(shap_tables)
shap_full.to_csv(OUT_DIR + "shap_all_features_by_position.csv", index=False, encoding="utf-8-sig")
shap_full.groupby("pos_group").head(10) \
         .to_csv(OUT_DIR + "shap_top10_by_position.csv", index=False, encoding="utf-8-sig")


# ===== [셀 4] Partial Dependence Plot — SHAP 상위 3개 + 나이·구단가치 =====
for pos in POSITIONS:
    X, y, X_tr, X_te, y_tr, y_te, feats = fitted[(pos, "data")]
    model = fitted[(pos, "XGBoost")]
    top3 = shap_full.query("pos_group == @pos").head(3)["feature"].tolist()
    pdp_vars = list(dict.fromkeys(top3 + [v for v in ["age_at_season_start", "club_market_value_in_eur"]
                                          if v in feats]))
    for v in pdp_vars:
        fig, ax = plt.subplots(figsize=(6, 4))
        PartialDependenceDisplay.from_estimator(model, X, [v], kind="average", ax=ax,
                                                line_kw={"color": "#2F6FB0", "linewidth": 2})
        ax.set_title(f"{pos} — PDP: {v}")
        plt.tight_layout()
        safe = "".join(ch if ch.isalnum() else "_" for ch in v)
        plt.savefig(OUT_DIR + f"{pos}_PDP_{safe}.png", dpi=200, bbox_inches="tight"); plt.show()


# ===== [셀 5] 가설 검증 요약표 (OLS 부호·유의성 + SHAP 순위·방향) =====
coef_df = pd.concat(coef_all)
hypo_rows = []
for pos in POSITIONS:
    feats = fitted[(pos, "data")][-1]
    for v in HYPO_VARS["COMMON"] + HYPO_VARS[pos]:
        if v not in feats:
            hypo_rows.append([pos, v, None, None, None, None, None, "최종 변수에 없음(필터링에서 제거)"])
            continue
        c = coef_df.query("pos_group == @pos and feature == @v").iloc[0]
        s = shap_full.query("pos_group == @pos and feature == @v").iloc[0]
        hypo_rows.append([pos, v, round(c["std_coef"], 4), round(c["p_value"], 4), c["significant_5pct"],
                          int(s["rank"]), s["direction"], ""])
hypo = pd.DataFrame(hypo_rows, columns=["pos_group", "feature", "OLS_std_coef", "OLS_p_value",
                                        "OLS_sig_5pct", "SHAP_rank", "SHAP_direction", "note"])
hypo.to_csv(OUT_DIR + "hypothesis_check.csv", index=False, encoding="utf-8-sig")
print(hypo.to_string(index=False))

print("\n저장 폴더:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)
