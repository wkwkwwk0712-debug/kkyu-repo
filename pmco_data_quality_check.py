"""PMCO 데이터 품질 점검: 사람이 평가하기 전 모델 출력 일관성을 검증한다.

사용 예: python pmco_data_quality_check.py pmco_commons_features_v3.csv
이 검사는 데이터와 규칙의 일관성만 확인하며, 인간 지각 정확도를 증명하지 않는다.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def main(path: str = "pmco_commons_features_v3.csv") -> int:
    file_path = Path(path)
    if not file_path.exists():
        print(f"파일을 찾을 수 없습니다: {file_path}")
        return 2
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    if "weight_profile" in df:
        df = df[df["weight_profile"].fillna("baseline") == "baseline"].copy()
    required = ["filename", "brightness", "saturation", "contrast", "complexity",
                "warmth", "energy", "valence", "bpm", "genre"]
    missing = [col for col in required if col not in df]
    if missing:
        print("필수 열이 없습니다:", missing)
        return 2
    if df.empty:
        print("분석할 행이 없습니다.")
        return 2

    numeric_cols = [x for x in required if x not in {"filename", "genre"}]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid_numeric = int((~np.isfinite(df[numeric_cols].to_numpy(dtype=float))).sum())
    bounded = [c for c in numeric_cols if c != "bpm"]
    outside_range = int((~df[bounded].apply(lambda x: x.between(0.0, 1.0))).sum().sum())
    dup_names = int(df["filename"].duplicated().sum())

    # 출력 규칙이 데이터에 그대로 재현되는지 확인
    expected_energy = (0.40 * df["complexity"] +
                       0.35 * df["saturation"] +
                       0.25 * df["contrast"]).clip(0, 1)
    energy_mismatch = int((np.abs(expected_energy - df["energy"]) > 1e-6).sum())
    expected_bpm = (55 + 95 * df["energy"]).round()
    bpm_mismatch = int((expected_bpm != df["bpm"]).sum())
    expected_genre = np.select(
        [df["energy"] < 0.33, df["energy"] < 0.67],
        ["ambient / minimalist", "acoustic / cinematic"],
        default="cinematic / energetic"
    )
    genre_mismatch = int((expected_genre != df["genre"]).sum())

    issues = {
        "중복 filename": dup_names,
        "비정상 숫자/결측값": invalid_numeric,
        "0~1 범위를 벗어난 특징값": outside_range,
        "Energy 매핑 불일치": energy_mismatch,
        "BPM 매핑 불일치": bpm_mismatch,
        "장르 매핑 불일치": genre_mismatch,
    }
    print(f"\nPMCO 데이터 품질 점검: {file_path.name} ({len(df)}행)")
    for k, n in issues.items():
        print(f"  {'PASS' if n == 0 else 'CHECK'} | {k}: {n}건")
    print("\n음악 장르 분포:")
    print(df["genre"].value_counts().to_string())
    print("\n에너지 범위: {:.3f} ~ {:.3f}".format(df["energy"].min(), df["energy"].max()))
    print("Valence 범위: {:.3f} ~ {:.3f}".format(df["valence"].min(), df["valence"].max()))
    print("Energy와 복잡도 상관계수: {:.3f}".format(df["energy"].corr(df["complexity"])))

    if df["genre"].value_counts(normalize=True).max() > 0.65:
        print("\n해석 주의: 하나의 장르 비중이 65%를 넘습니다. 원본 이미지 카테고리 편향 가능성을 확인하세요.")
    if df["valence"].max() - df["valence"].min() < 0.30:
        print("해석 주의: Valence 출력 범위가 좁습니다. 설문 결과로 지각적 적합도를 검증하세요.")
    print("\n주의: 위 검사는 모델 계산 일관성 확인이며, 음악 적합도 검증이 아닙니다.")
    return 1 if any(issues.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "pmco_commons_features_v3.csv"))
