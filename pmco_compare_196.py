"""PMCO: compare baseline and experimental scene-aware music mapping on a CSV.

Runs locally without an API key or image downloads. The input CSV is read-only.
Example (PowerShell, from the project directory):
    python pmco_compare_196.py

Requirements: pandas, numpy, Pillow, and pmco_core_final.py in same directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pmco_core_final import ImageFeatures, map_music, map_music_final


FEATURES = ["brightness", "saturation", "contrast", "complexity", "warmth"]
REQUIRED = ["filename", *FEATURES, "energy", "valence", "bpm", "genre"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare original and scene-aware PMCO mappings")
    parser.add_argument("--csv", type=Path, default=Path("results_v4/pmco_evaluation_combined_v4.csv"))
    parser.add_argument("--out", type=Path, default=Path("results_final"))
    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"CSV 파일을 찾지 못했습니다: {args.csv.resolve()}")

    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    missing = [name for name in REQUIRED if name not in df.columns]
    if missing:
        raise ValueError(f"필수 열이 없습니다: {missing}")
    if df.empty:
        raise ValueError("비어 있는 CSV입니다.")
    if df["filename"].isna().any() or df["filename"].duplicated().any():
        raise ValueError("빈 filename 또는 중복 파일명이 있습니다. 원본 데이터를 확인하세요.")
    if "scene_candidate" not in df:
        print("안내: scene_candidate 열이 없어 모든 사진을 기존 장르 규칙으로 처리합니다.")
        df["scene_candidate"] = pd.NA

    for col in [*FEATURES, "energy", "valence", "bpm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(df[[*FEATURES, "energy", "valence", "bpm"]].to_numpy(dtype=float)).all():
        raise ValueError("필요한 숫자 열에 결측치나 비정상 값이 있습니다.")

    records = []
    for row in df.itertuples(index=False, name=None):
        item = dict(zip(df.columns, row))
        features = ImageFeatures(**{k:float(item[k]) for k in FEATURES})
        scene = item["scene_candidate"]
        scene = "" if pd.isna(scene) else str(scene).strip().lower()

        baseline = map_music(features)
        candidate = map_music_final(
            features,
            scene_type=scene or None,
            genre_strategy="scene_experiment",
            valence_spread=1.0,  # Keep numerical valence unchanged in this genre experiment.
        )
        records.append({
            "filename": item["filename"],
            "scene_candidate": scene or "unlabeled",
            "baseline_energy": baseline.energy,
            "experiment_energy": candidate.energy,
            "baseline_valence": baseline.valence,
            "experiment_valence": candidate.valence,
            "baseline_bpm": baseline.bpm,
            "experiment_bpm": candidate.bpm,
            "baseline_genre": baseline.genre,
            "experiment_genre": candidate.genre,
            "baseline_instrument": baseline.instrument,
            "experiment_instrument": candidate.instrument,
            "genre_changed": baseline.genre != candidate.genre,
            "source_energy_diff": abs(float(item["energy"]) - baseline.energy),
            "source_valence_diff": abs(float(item["valence"]) - baseline.valence),
            "source_genre_match": item["genre"] == baseline.genre,
        })

    result = pd.DataFrame.from_records(records)
    if (result["source_energy_diff"] > 1e-6).any() or (result["source_valence_diff"] > 1e-6).any() or not result["source_genre_match"].all():
        raise ValueError("기존 CSV와 기준 알고리즘의 계산 결과가 불일치합니다. 설정/CSV 버전을 확인하세요.")

    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "pmco_before_after_196.csv", index=False, encoding="utf-8-sig")

    categories = sorted(set(result["baseline_genre"]) | set(result["experiment_genre"]))
    genre_dist = pd.DataFrame({
        "genre": categories,
        "baseline_count": [int((result["baseline_genre"] == c).sum()) for c in categories],
        "experiment_count": [int((result["experiment_genre"] == c).sum()) for c in categories],
    })
    genre_dist.to_csv(output / "pmco_genre_distribution_comparison.csv", index=False, encoding="utf-8-sig")

    by_scene = result.groupby("scene_candidate", dropna=False).agg(
        total_images=("filename", "size"),
        genre_changed=("genre_changed", "sum"),
        mean_energy=("baseline_energy", "mean"),
        mean_valence=("baseline_valence", "mean"),
    ).reset_index()
    by_scene.to_csv(output / "pmco_scene_comparison.csv", index=False, encoding="utf-8-sig")

    genre_changed = int(result["genre_changed"].sum())
    print(f"전체 이미지: {len(result)}장 / 고유 파일명: {result['filename'].nunique()}장")
    print(f"장르 변경: {genre_changed}장 ({genre_changed / len(result):.1%})")
    print(f"Energy 변화 최대: {(result['baseline_energy'] - result['experiment_energy']).abs().max():.6f}")
    print(f"Valence 변화 최대: {(result['baseline_valence'] - result['experiment_valence']).abs().max():.6f}")
    print("\n기존 장르 분포:")
    print(result["baseline_genre"].value_counts().to_string())
    print("\n실험 장르 분포:")
    print(result["experiment_genre"].value_counts().to_string())
    print("\n사진 유형별 비교:")
    print(by_scene.to_string(index=False))
    print(f"\n결과 CSV 저장: {output.resolve()}")
    print("주의: 장르 선택 규칙을 다양화한 것이며, 인간 평가에서 적합도가 개선되었음을 의미하지 않습니다.")
    print("주의: scene_candidate는 검색 기반 후보 라벨이며 이미지 내용 검수가 필요합니다.")


if __name__ == "__main__":
    main()
