"""PMCO V3 ③-2 replacement: 10-image human-rating weight experiment.

Input:
- results_v4/pmco_evaluation_combined_v4.csv (or same file in the working dir)
- pmco_human_ratings_long.csv: filename, human_energy_1to5, optional human_valence_1to5
  One row per (person, image); raw Likert scores stay on 1..5 scale.

Outputs in results_human_v4/:
- pmco_weight_validation_10images.csv
- pmco_before_after_predictions_10images.csv
This script never overwrites original files. 10 distinct images = exploratory analysis, not a generalizable optimum.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path('results_v4/pmco_evaluation_combined_v4.csv')
if not DATA.exists():
    DATA = Path('pmco_evaluation_combined_v4.csv')
RATINGS = Path('pmco_human_ratings_long.csv')
OUTPUT = Path('results_human_v4')

if not DATA.exists():
    raise FileNotFoundError('196장 통합 CSV가 없습니다: results_v4/pmco_evaluation_combined_v4.csv')
if not RATINGS.exists():
    raise FileNotFoundError('설문 입력 CSV가 없습니다: pmco_human_ratings_long.csv (설문 XLSX 변환 후 생성)')

features = pd.read_csv(DATA, encoding='utf-8-sig')
ratings = pd.read_csv(RATINGS, encoding='utf-8-sig')
if 'filename' not in features or 'filename' not in ratings:
    raise ValueError('두 파일 모두 filename 열이 필요합니다. 설문 사진 번호와 정확한 파일명 매핑이 선행되어야 합니다.')
features['filename'] = features['filename'].astype(str).str.strip()
ratings['filename'] = ratings['filename'].astype(str).str.strip()
if 'weight_profile' in features:
    features = features[features['weight_profile'].fillna('baseline') == 'baseline'].copy()
features = features.drop_duplicates('filename', keep='first')
# Remove placeholder rating columns from image feature data; the survey is the label source.
features = features.drop(columns=['human_energy_1to5', 'human_valence_1to5'], errors='ignore')

specs = [
    ('human_energy_1to5', ['complexity', 'saturation', 'contrast'], np.array([.40, .35, .25])),
    ('human_valence_1to5', ['brightness', 'warmth', 'saturation'], np.array([.45, .35, .20])),
]
weights = np.asarray([(a/20, b/20, (20-a-b)/20)
                      for a in range(21) for b in range(21-a)], dtype=float)
summary, predictions = [], []

for label, predictors, baseline in specs:
    if label not in ratings:
        print(f'{label}: 설문에 열이 없어 생략합니다.')
        continue
    r = ratings[['filename', label]].copy()
    r[label] = pd.to_numeric(r[label], errors='coerce')
    r = r.dropna(subset=['filename', label])
    if r.empty:
        print(f'{label}: 유효 응답이 없어 생략합니다.')
        continue
    if not r[label].between(1, 5).all():
        raise ValueError(f'{label}: 설문 원본 점수는 반드시 1~5여야 합니다.')
    people_per_image = r.groupby('filename')[label].size()
    mean_score = r.groupby('filename', as_index=False)[label].mean()
    matched = features[['filename', *predictors]].merge(mean_score, on='filename', how='inner')
    N = len(matched)
    print(f'\n{label}: 설문 응답이 매칭된 사진 {N}장, 총 응답행 {len(r)}개')
    if N < 10:
        print('  10장의 고유 사진을 모두 연결해야 LOOCV를 진행합니다. 파일명 매핑을 먼저 확인하세요.')
        continue
    X = matched[predictors].to_numpy(float)
    y = matched[label].to_numpy(float)  # No normalization: retain human 1..5 ratings.
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f'{label}: 입력 특징/설문값에 결측 또는 무한대가 있습니다.')

    def to_survey_scale(x, w):
        # Map model prediction 0..1 to the SAME human-rating scale 1..5.
        # The human survey itself is never normalized or modified.
        return 1.0 + 4.0 * (x @ w)

    cv_base = np.zeros(N)
    cv_learn = np.zeros(N)
    fold_weights = []
    for held_out in range(N):
        train = np.arange(N) != held_out
        pred_train = to_survey_scale(X[train], weights.T)
        train_mae = np.mean(np.abs(pred_train - y[train, None]), axis=0)
        # Small regularizer avoids extreme weights on a tiny 10-image dataset.
        objective = train_mae + 0.02 * np.linalg.norm(weights - baseline, axis=1)
        best = weights[int(np.argmin(objective))]
        fold_weights.append(best)
        cv_base[held_out] = to_survey_scale(X[held_out], baseline)
        cv_learn[held_out] = to_survey_scale(X[held_out], best)

    full_err = np.mean(np.abs(to_survey_scale(X, weights.T) - y[:, None]), axis=0)
    full_objective = full_err + 0.02 * np.linalg.norm(weights - baseline, axis=1)
    candidate = weights[int(np.argmin(full_objective))]
    baseline_mae = float(np.mean(abs(cv_base - y)))
    candidate_mae = float(np.mean(abs(cv_learn - y)))
    summary.append({
        'target': label, 'unique_images': N, 'survey_rows_valid': len(r),
        'baseline_weights': '/'.join(map(str, baseline.round(3))),
        'candidate_weights_all_data': '/'.join(map(str, candidate.round(3))),
        'LOOCV_baseline_MAE_1to5': baseline_mae,
        'LOOCV_candidate_MAE_1to5': candidate_mae,
        'MAE_reduction_positive_is_better': baseline_mae - candidate_mae,
        'interpretation': 'exploratory_only_10_images',
    })
    for i, name in enumerate(matched['filename']):
        predictions.append({
            'target': label, 'filename': name,
            'n_raters': int(people_per_image[name]),
            'human_mean_1to5': y[i],
            'baseline_pred_1to5': cv_base[i],
            'loocv_candidate_pred_1to5': cv_learn[i],
            'baseline_abs_error': abs(cv_base[i]-y[i]),
            'candidate_abs_error': abs(cv_learn[i]-y[i]),
        })
    print(f'  LOOCV 기존 MAE={baseline_mae:.3f}; 후보 MAE={candidate_mae:.3f}; 최종 후보 가중치={tuple(candidate.round(2))}')

if summary:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUTPUT/'pmco_weight_validation_10images.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(predictions).to_csv(OUTPUT/'pmco_before_after_predictions_10images.csv', index=False, encoding='utf-8-sig')
    print('\n결과 저장:', OUTPUT.resolve())
    print('주의: 사진 10장만으로 찾은 가중치는 예비 후보입니다. 다른 사진에서 추가 검증이 필요합니다.')
else:
    print('\n가중치 탐색을 진행할 유효한 평가 사진이 없습니다. 설문 매핑부터 점검하세요.')
