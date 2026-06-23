import sys
sys.path.insert(0, '.')

print('=== Testing ETL pipeline ===')
from src.etl_pipeline import run_etl
df = run_etl(n_records=3000)
print(f'ETL OK: {len(df)} rows, {df.is_fraud.sum()} fraud')

print('\n=== Testing feature engineering ===')
from src.feature_engineering import build_features, save_artifacts
X_train, X_test, y_train, y_test, feat_names, arts = build_features(df)
save_artifacts(arts)
print(f'Features OK: {len(feat_names)} features, X_train={X_train.shape}')

print('\n=== Testing model training ===')
from src.model_trainer import train_all_models
out = train_all_models(X_train, X_test, y_train, y_test, feat_names)
best = out['best_model_name']
auc = out['best_auc_roc']
print(f'Models OK: best={best} AUC={auc:.4f}')
for name, metrics in out['results'].items():
    print(f'  {name}: AUC-ROC={metrics["auc_roc"]:.4f} F1={metrics["f1"]:.4f}')

print('\n=== Testing report generation ===')
from src.report_generator import generate_report
generate_report(training_output=out)
print('Report OK: report/fraud_detection_report.md')

print('\n=== ALL TESTS PASSED ===')
