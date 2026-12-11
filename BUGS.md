
# BUGS.md – ML Utility Bug Fixes

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | Uppercase and space-containing labels are not encoded correctly. | Direct dictionary lookup without normalizing input. | Applied strip() and lower() before lookup. | Tested uppercase and whitespace variations. |
| 2 | split_and_scale | Test data influences the scaler. | Scaler was fitted before splitting the dataset. | Split first and fit the scaler only on training data. | Checked the training data mean using a known dataset. |
| 3 | apply_threshold | Probability equal to 0.5 is incorrectly classified as 0. | Used > instead of >=. | Changed comparison to >=. | Tested a probability exactly equal to the threshold. |
| 4 | confusion_counts | False positives and false negatives are counted incorrectly. | FP and FN conditions were reversed. | Corrected the conditions. | Compared results with a manually calculated confusion matrix. |
| 5 | precision_recall | ZeroDivisionError occurs when the denominator is zero. | No zero-denominator check. | Return 0.0 when the denominator is zero. | Tested predictions with no positive results. |
| 6 | f1 | F1 score is calculated incorrectly. | Used arithmetic mean instead of harmonic mean. | Used the harmonic mean formula with a zero check. | Compared the result with the expected F1 score. |
