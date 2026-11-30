"""PMCO v3 ③-2 replacement for 10-photo survey validation.

Run from your VS Code project folder:
    python pmco_human_weight_validation_v4.py

Required files in same folder:
    pmco_human_ratings_long.csv
    PMCO_설문사진_선정10장.csv
Feature file (preferred):
    results_v4/pmco_evaluation_combined_v4.csv
Fallback:
    pmco_evaluation_combined_v3.csv

No survey response normalization: human labels stay on the original 1-5 scale.
Only the 0-1 model output is converted to 1+4*output for comparison.
10 images are only enough for exploratory candidate evaluation, not a
statistically established global optimum.
"""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np

ROOT = Path.cwd()
RATINGS = ROOT / 'pmco_human_ratings_long.csv'
PHOTO_MAP = ROOT / 'PMCO_설문사진_선정10장.csv'
FEATURE_PATHS = [
    ROOT / 'results_v4/pmco_evaluation_combined_v4.csv',
    ROOT / 'pmco_evaluation_combined_v4.csv',
    ROOT / 'pmco_evaluation_combined_v3.csv',
]
OUTPUT = ROOT / 'results_human_v4'


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'필수 파일이 없습니다: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    photos = read_csv(PHOTO_MAP)
    ratings = read_csv(RATINGS)
    feature_path = next((p for p in FEATURE_PATHS if p.is_file()), None)
    if feature_path is None:
        raise FileNotFoundError('v4 또는 v3 통합 특징 CSV가 필요합니다.')
    print('사용 특징 데이터:', feature_path)
    features = read_csv(feature_path)
    # Prefer original (baseline) records and retain one record per filename.
    feature_map = {}
    for row in features:
        if (row.get('weight_profile') or 'baseline') != 'baseline':
            continue
        feature_map.setdefault(row['filename'].strip(), row)

    if len(photos) != 10:
        raise ValueError(f'사진 10장이 필요합니다. 현재 {len(photos)}장')
    missing = [p['filename'] for p in photos if p['filename'].strip() not in feature_map]
    if missing:
        raise ValueError('기존 특징 데이터와 파일명이 일치하지 않습니다: '+str(missing[:5]))

    # Use a single average per image, not 90 observations as independent images.
    grouped = defaultdict(lambda: defaultdict(list))
    for row in ratings:
        filename = row['filename'].strip()
        for label in ('human_energy_1to5', 'human_valence_1to5'):
            value = row.get(label, '').strip()
            if not value:
                continue
            score = float(value)
            if not np.isfinite(score) or not (1 <= score <= 5):
                raise ValueError(f'{filename}의 {label}은 1~5점이어야 합니다.')
            grouped[filename][label].append(score)

    baseline_specs = [
        ('energy', 'human_energy_1to5', ['complexity', 'saturation', 'contrast'],
         np.array([0.40, 0.35, 0.25])),
        ('valence', 'human_valence_1to5', ['brightness', 'warmth', 'saturation'],
         np.array([0.45, 0.35, 0.20])),
    ]
    candidates = np.array([(a/20, b/20, (20-a-b)/20)
                           for a in range(21) for b in range(21-a)], dtype=float)
    summary, comparisons = [], []
    for name, label, predictors, baseline in baseline_specs:
        filenames = [p['filename'].strip() for p in photos]
        missing_scores = [f for f in filenames if not grouped[f][label]]
        if missing_scores:
            print(name, '점수가 없는 사진:', missing_scores)
            continue
        X = np.array([[float(feature_map[f][c]) for c in predictors] for f in filenames])
        y = np.array([np.mean(grouped[f][label]) for f in filenames])  # 1..5 그대로
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError('특징값 또는 사람이 매긴 점수에 비정상 숫자가 있습니다.')
        if len(X) < 10:
            print(name, '10장의 사진이 모이지 않아 학습을 보류합니다.')
            continue
        # LOOCV: fit using nine images and predict the held-out tenth.
        baseline_pred = 1+4*(X@baseline)
        cv_candidate_pred = np.zeros(len(y))
        for held_out in range(len(y)):
            train = np.arange(len(y)) != held_out
            pred_train = 1 + 4*(X[train]@candidates.T)
            loss = np.mean(np.abs(pred_train-y[train, None]), axis=0)
            objective = loss + 0.02*np.linalg.norm(candidates-baseline, axis=1)
            best = candidates[int(np.argmin(objective))]
            cv_candidate_pred[held_out] = 1+4*(X[held_out]@best)
        # A separate all-ten fit is a deployable candidate, NOT a validated winner.
        full_pred = 1 + 4*(X@candidates.T)
        full_loss = np.mean(np.abs(full_pred-y[:, None]), axis=0)
        full_objective = full_loss+0.02*np.linalg.norm(candidates-baseline,axis=1)
        candidate = candidates[int(np.argmin(full_objective))]
        mae_baseline = float(np.mean(np.abs(baseline_pred-y)))
        mae_candidate = float(np.mean(np.abs(cv_candidate_pred-y)))
        summary.append({
            'target':name, 'n_unique_images':len(y),
            'baseline_weights':'/'.join(f'{v:.2f}' for v in baseline),
            'candidate_weights_all_10':'/'.join(f'{v:.2f}' for v in candidate),
            'LOOCV_baseline_MAE_1to5':mae_baseline,
            'LOOCV_candidate_MAE_1to5':mae_candidate,
            'LOOCV_MAE_reduction':mae_baseline-mae_candidate,
            'interpretation':'exploratory_only; verify Image1..10 order'
        })
        for i,f in enumerate(filenames):
            comparisons.append({
                'target':name,'photo_id':photos[i]['photo_id'],'filename':f,
                'n_raters':len(grouped[f][label]),
                'human_mean_1to5':float(y[i]),
                'baseline_pred_1to5':float(baseline_pred[i]),
                'cv_candidate_pred_1to5':float(cv_candidate_pred[i]),
                'baseline_abs_error':abs(float(baseline_pred[i]-y[i])),
                'candidate_abs_error':abs(float(cv_candidate_pred[i]-y[i]))
            })
        print(f'{name}: 기존 MAE={mae_baseline:.3f} / 후보 LOOCV MAE={mae_candidate:.3f}; '
              f'후보 가중치={tuple(candidate.round(2))}')
        if mae_candidate >= mae_baseline:
            print('  [주의] 교차검증에서 개선되지 않았으므로 기존 가중치 유지 권장')
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT/'pmco_weight_validation_10images.csv', summary)
    write_csv(OUTPUT/'pmco_before_after_predictions_10images.csv', comparisons)
    print('결과 CSV:', OUTPUT.resolve())
    print('사람의 원본 1~5점은 정규화하지 않았습니다. 사진 순서 매칭은 반드시 확인하세요.')


if __name__ == '__main__':
    run()
