# 04. 연봉+TM ↔ 한 시즌 전 경기 스탯 매칭 (시차 매칭)
# 연봉은 지난 시즌 활약을 보고 정해지므로 연봉 시즌 t 에 스탯 시즌 t-1 을 붙인다.
# 이름 유사도 상위 5명 후보를 이름·출생연도·국적·팀 가중 신뢰도로 다시 줄 세우고
# 확정(82 이상)만 사용한다. 이적생은 팀이 바뀌는 게 정상이라 팀 가중치를 절반으로 낮춘다.
# 실행 전: pip install rapidfuzz unidecode

# -*- coding: utf-8 -*-
"""
축구 선수 [연봉+트랜스퍼마켓 통합] × [시즌별 스탯] 시차(time-lag) 퍼지 매칭 파이프라인
============================================================================
[작업 1] 오매칭(stale-push) 행 정제
[작업 2] 한 시즌 전(previous season) 스탯과의 다단계 퍼지 매칭

설계 원칙
- 선수의 '신원'은 이름이 아니라 (이름 + 출생연도 + 국적) 조합으로 식별한다.
  팀은 이적 때문에 시즌마다 바뀌므로 '하드 필터'가 아니라 '신뢰도 가산점'으로만 쓴다.
- 시즌별 블로킹으로 비교 대상을 좁혀 대용량에서도 안정적으로 동작시킨다.
- 단일 이름 점수 대신 가중 복합 점수(confidence)로 accept / review / reject 3분류한다.
"""

import re
import numpy as np
import pandas as pd
from unidecode import unidecode
from rapidfuzz import process, fuzz

# --------------------------------------------------------------------------- #
# 0. 설정값 (튜닝 포인트를 한 곳에 모음)
# --------------------------------------------------------------------------- #
# 코랩에서 파일 업로드 후 경로만 맞춰 주세요. (좌측 파일 탭에 올렸다면 아래 그대로)
WAGE_PATH  = "/content/drive/MyDrive/wage_tm_FINAL_MATCHED_with_manual2.csv"
STATS_PATH = "/content/drive/MyDrive/top5_players_3_seasons_integrated.csv"
OUT_PATH   = "/content/drive/MyDrive/wage_tm_stats_MATCHED.csv"

# 복합 신뢰도 가중치 (합 = 1.0)
W_NAME, W_BORN, W_NATION, W_TEAM = 0.55, 0.20, 0.15, 0.10

# 확정/검토 임계값
ACCEPT_TH   = 82.0     # 이 이상이면 자동 확정
REVIEW_TH   = 65.0     # 이 사이면 사람이 검토(review)
NAME_FLOOR  = 70.0     # 이름 유사도 최소 하한 (동명이인 오결합 방지)
CAND_TOPN   = 5        # 이름 후보 top-N (동명이인 대비, 복합점수로 재정렬)

# [작업 1] 진짜 동일인이라 보존해야 하는 별명 화이트리스트 (이름 정규화 후 비교)
SAME_PERSON_WHITELIST = {"kike"}   # 'Kiké' ↔ 'Kike García'


# --------------------------------------------------------------------------- #
# 1. 공통 정규화 유틸
# --------------------------------------------------------------------------- #
def norm_name(x: str) -> str:
    """발음기호 제거 → 소문자 → 영숫자/공백만 → 공백 정리."""
    if pd.isna(x):
        return ""
    x = unidecode(str(x)).lower()
    x = re.sub(r"[^a-z0-9 ]", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def norm_nation(x: str) -> str:
    """W의 'eng ENG' / S의 'ENG' 모두 → 3글자 대문자 코드로 통일."""
    if pd.isna(x):
        return ""
    toks = re.findall(r"[A-Za-z]+", str(x))
    if not toks:
        return ""
    # 마지막 토큰을 코드로 (W는 'eng ENG' → 'ENG', S는 'ENG' → 'ENG')
    return toks[-1].upper()


def birth_year_from_dob(x):
    """'1998-05-14' → 1998. 실패 시 NaN."""
    if pd.isna(x):
        return np.nan
    m = re.search(r"(\d{4})", str(x))
    return int(m.group(1)) if m else np.nan


# --------------------------------------------------------------------------- #
# 2. [작업 1] 오매칭 정제
# --------------------------------------------------------------------------- #
def clean_mismatches(w: pd.DataFrame) -> pd.DataFrame:
    """
    'unmatched' 인데도 TM 페이로드가 남아있는 행(= 다른 선수 정보가 밀려 들어온
    stale-push 오매칭)의 TM/score/market_value 칼럼을 NaN으로 초기화한다.
    단, 화이트리스트(별명) 동일인은 보존하고 match_status를 'matched_manual'로 둔다.

    ※ 데이터 주의: 요청서의 'name_score < 60' 규칙은 이 파일에는 그대로 적용되지
       않는다(아래 print 참고). 실제 stale-push 행의 name_score 는 62~67 이고,
       오히려 진짜 동일인 'Kiké' 가 53.33 이다. 따라서 점수 임계값 대신
       "unmatched 인데 TM 데이터가 채워져 있음" 이라는 더 견고한 신호를 사용한다.
    """
    df = w.copy()

    # 정리 대상 칼럼: _tm 접미사 + market_value + score/diff 계열
    tm_cols     = [c for c in df.columns if c.endswith("_tm")]
    extra_tm    = [c for c in ["date_of_birth", "age_at_season_start", "league_name",
                               "appearances_count", "tm_minutes_played", "tm_goals",
                               "tm_assists", "country_of_citizenship", "position",
                               "sub_position", "player_club_id", "prev_player_club_id",
                               "is_transferred", "tm_row_id"] if c in df.columns]
    mv_cols     = [c for c in df.columns if "market_value" in c]
    score_cols  = [c for c in df.columns if "score" in c.lower()
                   or c in ("age_diff", "retry_age_diff", "match_reason",
                            "retry_reason", "retry_status", "rule_passed")]
    cols_to_clean = sorted(set(tm_cols + extra_tm + mv_cols + score_cols))

    # stale-push 후보: unmatched + TM 식별자(player_name_tm)가 살아있음
    is_unmatched = df["match_status"].eq("unmatched")
    has_tm       = df["player_name_tm"].notna()
    norm_player  = df["player"].map(norm_name)
    is_whitelist = norm_player.isin(SAME_PERSON_WHITELIST)

    stale_mask = is_unmatched & has_tm & ~is_whitelist
    keep_mask  = is_unmatched & has_tm & is_whitelist   # 별명 동일인: 보존

    # 참고용 진단 출력
    print("── [작업 1] 오매칭 정제 ──────────────────────────────")
    print(f"  unmatched 행            : {is_unmatched.sum()}")
    print(f"  └ TM 데이터 잔존(밀림) : {(is_unmatched & has_tm).sum()}")
    print(f"  정제 대상(stale-push)   : {stale_mask.sum()}  → TM/score/market NaN 초기화")
    if stale_mask.any():
        print(df.loc[stale_mask, ['player', 'squad', 'season',
                                  'name_score', 'player_name_tm', 'club_name_tm']]
              .to_string(index=False))
    print(f"  보존(별명 동일인)       : {keep_mask.sum()}  → match_status='matched_manual'")
    # 요청서가 가정한 'name_score<60' 규칙이 실제로 잡는 행과의 차이를 명시
    legacy_rule = is_unmatched & (df["name_score"] < 60)
    print(f"  (참고) 요청서 규칙 name_score<60 & unmatched 해당 행: {legacy_rule.sum()}개 "
          f"— 실제 stale-push와 불일치하므로 미사용")
    print("──────────────────────────────────────────────────────")

    df.loc[stale_mask, cols_to_clean] = np.nan
    df.loc[stale_mask, "match_status"] = "unmatched_cleaned"
    df.loc[keep_mask, "match_status"]  = "matched_manual"

    return df


# --------------------------------------------------------------------------- #
# 3. [작업 2] 시차 퍼지 매칭
# --------------------------------------------------------------------------- #
def wage_season_to_stats_season(season_code_wage) -> str:
    """
    통합 시즌 → '한 시즌 전' 스탯 시즌 코드.
    통합 season_code_wage = 끝연도 2자리 (2023-2024 → 24).
    한 시즌 전 스탯 = (끝-2)/(끝-1)  예) 24 → '22/23'
    """
    if pd.isna(season_code_wage):
        return ""
    c = int(season_code_wage)
    return f"{(c - 2) % 100:02d}/{(c - 1) % 100:02d}"


def build_stats_index(stats: pd.DataFrame) -> dict:
    """시즌별로 정규화된 이름 리스트와 메타를 미리 만들어 둔다(블로킹)."""
    s = stats.copy()
    s["_name"]   = s["player"].map(norm_name)
    s["_nation"] = s["nation_"].map(norm_nation)
    s["_born"]   = pd.to_numeric(s["born_"], errors="coerce")
    s["_team"]   = s["team"].map(norm_name)

    index = {}
    for season, grp in s.groupby("season"):
        grp = grp.reset_index(drop=True)
        index[season] = {
            "df": grp,
            # extract 후보군: {원본행 인덱스: 정규화 이름}
            "choices": {i: nm for i, nm in enumerate(grp["_name"]) if nm},
        }
    return index


def team_similarity(stats_team_norm: str, *wage_team_fields) -> float:
    """스탯 팀명 vs (squad, club_name_tm, prev_club_name_tm 등) 중 best 유사도."""
    best = 0.0
    for f in wage_team_fields:
        fn = norm_name(f)
        if fn and stats_team_norm:
            best = max(best, fuzz.token_set_ratio(stats_team_norm, fn))
    return best


def match_stats(w_clean: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """정제된 통합 데이터에 한 시즌 전 스탯을 붙인다."""
    df = w_clean.copy()
    df["_name"]       = df["player"].map(norm_name)
    df["_nation"]     = df["nation"].map(norm_nation)
    df["_born"]       = df["date_of_birth"].map(birth_year_from_dob)
    df["_tgt_season"] = df["season_code_wage"].map(wage_season_to_stats_season)

    sidx = build_stats_index(stats)
    stat_cols = [c for c in stats.columns]   # 붙일 스탯 칼럼 전체

    results = []
    for ridx, row in df.iterrows():
        rec = {"wage_row_id": row.get("wage_row_id", ridx)}
        tgt = row["_tgt_season"]
        block = sidx.get(tgt)

        if not block or not block["choices"] or not row["_name"]:
            rec.update(stat_match_status="no_candidate", stat_confidence=np.nan,
                       stat_name_score=np.nan, stat_season=tgt, stat_player=np.nan)
            results.append(rec)
            continue

        # 1차: 이름 퍼지 top-N 후보 (블로킹된 시즌 서브셋 안에서만)
        #   ※ top-1만 보면 동명이인일 때 born/nation이 어긋난 엉뚱한 후보를 잡고
        #     탈락시키는 함정이 있다. 그래서 후보 N개를 받아 '복합 점수'로 재정렬한다.
        cands = process.extract(
            row["_name"], block["choices"],
            scorer=fuzz.WRatio, score_cutoff=NAME_FLOOR, limit=CAND_TOPN,
        )
        if not cands:
            rec.update(stat_match_status="name_below_floor", stat_confidence=np.nan,
                       stat_name_score=np.nan, stat_season=tgt, stat_player=np.nan)
            results.append(rec)
            continue

        transferred = float(row.get("is_transferred") or 0) == 1.0
        # 이적생은 시즌 간 팀이 달라지는 게 정상 → 팀 점수 가중치를 절반으로 완화
        w_team_eff = W_TEAM * (0.5 if transferred else 1.0)
        w_sum = W_NAME + W_BORN + W_NATION + w_team_eff

        # 후보별 복합 점수 산정 후 best 선택 (multi-index 스코어링)
        best_pack = None
        for cand_name, name_score, cand_i in cands:
            cand = block["df"].iloc[cand_i]
            # 2차: 출생연도 검증
            if pd.notna(row["_born"]) and pd.notna(cand["_born"]):
                dy = abs(int(row["_born"]) - int(cand["_born"]))
                born_score = 100.0 if dy == 0 else (60.0 if dy == 1 else 0.0)
            else:
                born_score = 50.0   # 정보 없음 → 중립
            # 2차: 국적 검증
            nation_score = (100.0 if row["_nation"] and row["_nation"] == cand["_nation"]
                            else (50.0 if not row["_nation"] or not cand["_nation"] else 0.0))
            # 3차: 이적 고려 팀 조율 (squad / 현 TM클럽 / 이전 TM클럽 중 best)
            team_score = team_similarity(
                cand["_team"], row.get("squad"),
                row.get("club_name_tm"), row.get("prev_club_name_tm"),
            )
            confidence = (W_NAME * name_score + W_BORN * born_score
                          + W_NATION * nation_score + w_team_eff * team_score) / w_sum
            pack = (confidence, name_score, born_score, nation_score, team_score, cand)
            if best_pack is None or confidence > best_pack[0]:
                best_pack = pack

        confidence, name_score, born_score, nation_score, team_score, cand = best_pack

        if confidence >= ACCEPT_TH:
            status = "matched"
        elif confidence >= REVIEW_TH:
            status = "review"
        else:
            status = "rejected"

        rec.update(
            stat_match_status=status,
            stat_confidence=round(confidence, 2),
            stat_name_score=round(name_score, 2),
            stat_born_score=born_score,
            stat_nation_score=nation_score,
            stat_team_score=round(team_score, 2),
            stat_is_transferred=int(transferred),
            stat_season=tgt,
            stat_player=cand["player"],
        )
        # 확정/검토 건만 실제 스탯 칼럼을 접두사 stat_ 로 부착
        if status in ("matched", "review"):
            for c in stat_cols:
                rec[f"stat_{c}"] = cand[c]
        results.append(rec)

    res = pd.DataFrame(results)
    out = df.drop(columns=["_name", "_nation", "_born", "_tgt_season"]).reset_index(drop=True)
    out = pd.concat([out, res.drop(columns=["wage_row_id"])], axis=1)
    return out


# --------------------------------------------------------------------------- #
# 4. 요약 통계
# --------------------------------------------------------------------------- #
def summarize(df: pd.DataFrame) -> None:
    n = len(df)
    print("\n── [작업 2] 시차 퍼지 매칭 요약 ──────────────────────")
    print(f"  전체 행                : {n}")
    vc = df["stat_match_status"].value_counts(dropna=False)
    for k, v in vc.items():
        print(f"    {str(k):20s}: {v:5d}  ({v / n * 100:5.1f}%)")

    ok = df["stat_match_status"].isin(["matched", "review"])
    print(f"  매칭(matched+review)   : {ok.sum()}  ({ok.mean() * 100:.1f}%)")
    if df["stat_confidence"].notna().any():
        print(f"  confidence 평균/중앙   : "
              f"{df['stat_confidence'].mean():.1f} / {df['stat_confidence'].median():.1f}")

    print("  시즌별 매칭률(타깃 스탯 시즌 기준):")
    for season, grp in df.groupby("stat_season"):
        if season == "":
            continue
        m = grp["stat_match_status"].isin(["matched", "review"]).mean()
        print(f"    {season} : {m * 100:5.1f}%  (n={len(grp)})")
    print("──────────────────────────────────────────────────────")


# --------------------------------------------------------------------------- #
# 5. 실행
# --------------------------------------------------------------------------- #
def main():
    wage  = pd.read_csv(WAGE_PATH, low_memory=False)
    stats = pd.read_csv(STATS_PATH, low_memory=False)

    wage_clean = clean_mismatches(wage)
    merged     = match_stats(wage_clean, stats)
    summarize(merged)

    merged.to_csv(OUT_PATH, index=False)
    print(f"\n저장 완료: {OUT_PATH}  (shape={merged.shape})")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# 4-2. 확정 매칭만 남기기
# ---------------------------------------------------------------------
import pandas as pd

# 1. 3차 통합 완료된 데이터셋 로드
file_path = "/content/drive/MyDrive/wage_tm_stats_MATCHED.csv"
df = pd.read_csv(file_path, low_memory=False)

print(f"필터링 전 전체 데이터 행 수: {len(df)}개")

# 2. stat_match_status가 정확히 'matched'인 행만 추출
# (review, rejected, name_below_floor, no_candidate 등 위험군 전원 제거)
df_clean = df[df['stat_match_status'] == 'matched'].copy()

# 3. 데이터가 잘 정제되었는지 중간 확인
print(f"필터링 후 가용 데이터 행 수: {len(df_clean)}개")
print(f"제거된 위험군(Noise) 행 수: {len(df) - len(df_clean)}개")

# 4. 분석에 방해되는 임시 가공용 컬럼 제거 (선택 사항)
# 매칭 프로세스를 위해 생성되었던 stat_match_status나 스코어 컬럼들이
# 이후 머신러닝이나 통계 분석에 필요 없다면 여기서 깔끔하게 드롭할 수 있습니다.
# 만약 남겨두고 싶으시다면 아래 라인을 주석 처리해 주세요.
cols_to_drop = ['stat_match_status', 'stat_confidence', 'stat_name_score',
                'stat_born_score', 'stat_nation_score', 'stat_team_score']
df_clean = df_clean.drop(columns=[col for col in cols_to_drop if col in df_clean.columns])

# 5. 최종 깨끗한 분석용 마스터 데이터셋 저장
output_path = "/content/drive/MyDrive/wage_tm_stats_FINAL.csv"
df_clean.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n" + "="*60)
print(f"완벽하게 정제된 데이터셋이 저장되었습니다!")
print(f"저장 경로: {output_path}")
print(f"최종 데이터 구조(Shape): {df_clean.shape}")
print("="*60)