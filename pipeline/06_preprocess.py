# 06. 전처리: 출전시간 필터 → 포지션 재분류 → 결측치 → 연봉 log 변환
# 결과: wage_tm_stats_minutes_gt450_NO_GK_MISSING_HANDLED_LOG_WAGE.csv (4,006행)
import os
os.chdir("/content/drive/MyDrive")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================================
# 3-1. 시즌당 출전시간 450분 초과 선수만 남기기
# =====================================================================
df = pd.read_csv("wage_tm_stats_FINAL_MASTER3.csv")
print("필터링 전:", df.shape)

df_filtered = df[df["tm_minutes_played"] > 450].copy()

print("필터링 후:", df_filtered.shape)
print("제거된 행 수:", len(df) - len(df_filtered))
print(df_filtered["season"].value_counts().sort_index())

df_filtered.to_csv("wage_tm_stats_FILTERED_minutes_gt450.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# 3-2. 포지션 재분류 (FW / MF / DF / GK) 후 GK 제거
# =====================================================================
df = pd.read_csv("wage_tm_stats_FILTERED_minutes_gt450.csv")
print("포지션 재분류 전:", df.shape)

pos_map = {
    "Attack": "FW",
    "Midfield": "MF",
    "Defender": "DF",
    "Goalkeeper": "GK"
}
df["pos_group"] = df["position"].map(pos_map)

print("원본 position 분포")
print(df["position"].value_counts(dropna=False))
print("\npos_group 분포 - GK 제거 전")
print(df["pos_group"].value_counts(dropna=False))
print("\n매핑 안 된 행 수:", df["pos_group"].isna().sum())

df_pos = df[df["pos_group"].isin(["FW", "MF", "DF"])].copy()
print("\nGK 제거 후:", df_pos.shape)
print(df_pos["pos_group"].value_counts())

df_pos.to_csv("wage_tm_stats_minutes_gt450_POS_RECLASSIFIED_NO_GK.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# 3-3. 결측치 처리
# =====================================================================
df = pd.read_csv("wage_tm_stats_minutes_gt450_POS_RECLASSIFIED_NO_GK.csv")
print("결측치 처리 전:", df.shape)

# stat_ 컬럼 중 문자형 숫자 변환
converted_cols = []
for col in df.columns:
    if col.startswith("stat_") and col != "stat_season":
        if not pd.api.types.is_numeric_dtype(df[col]):
            cleaned = (
                df[col].astype(str)
                .str.replace(",", ".", regex=False)
                .str.replace("%", "", regex=False)
                .str.strip()
                .replace({"nan": np.nan, "None": np.nan, "": np.nan, "-": np.nan})
            )
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().sum() > 0:
                df[col] = converted
                converted_cols.append(col)

print("숫자형으로 변환한 stat 컬럼 수:", len(converted_cols))

# 결측률 확인 후 30% 이상 컬럼 제거
missing_rate = df.isna().mean().sort_values(ascending=False)
print("\n결측률 상위 20개")
print(missing_rate.head(20))

drop_cols = missing_rate[missing_rate >= 0.30].index.tolist()
print("\n제거할 컬럼")
print(drop_cols)

df_clean = df.drop(columns=drop_cols).copy()

# 수치형 컬럼 결측치: 포지션별 중앙값으로 대체
num_cols = df_clean.select_dtypes(include="number").columns
for col in num_cols:
    df_clean[col] = df_clean.groupby("pos_group")[col].transform(
        lambda x: x.fillna(x.median())
    )
    # 특정 포지션 전체가 결측이면 전체 중앙값으로 한 번 더 대체
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

print("\n결측치 처리 후:", df_clean.shape)
print("남은 수치형 결측치 수:", df_clean[num_cols].isna().sum().sum())
print("\n남은 결측치 상위 20개")
print(df_clean.isna().sum().sort_values(ascending=False).head(20))

df_clean.to_csv("wage_tm_stats_minutes_gt450_NO_GK_MISSING_HANDLED.csv", index=False, encoding="utf-8-sig")

# =====================================================================
# 3-4. 이상치 처리: 연봉 log 변환
# =====================================================================
df = pd.read_csv("wage_tm_stats_minutes_gt450_NO_GK_MISSING_HANDLED.csv")
print("이상치 처리 전:", df.shape)
print(df["annual_wage_eur"].describe())
print("log 변환 전 왜도:", df["annual_wage_eur"].skew())

df["log_annual_wage_eur"] = np.log1p(df["annual_wage_eur"])
print("log 변환 후 왜도:", df["log_annual_wage_eur"].skew())

plt.figure(figsize=(8, 5))
sns.histplot(df["annual_wage_eur"], bins=50)
plt.title("Annual Wage Distribution Before Log Transformation")
plt.xlabel("Annual Wage EUR")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(df["log_annual_wage_eur"], bins=50)
plt.title("Annual Wage Distribution After Log Transformation")
plt.xlabel("Log Annual Wage EUR")
plt.ylabel("Count")
plt.show()

df.to_csv("wage_tm_stats_minutes_gt450_NO_GK_MISSING_HANDLED_LOG_WAGE.csv", index=False, encoding="utf-8-sig")
print("저장 완료:", df.shape)
