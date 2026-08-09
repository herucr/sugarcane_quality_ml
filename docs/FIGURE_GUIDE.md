# Panduan penggunaan gambar Tahap 8

## Rekomendasi penempatan

| Berkas | Status yang disarankan | Alasan |
|---|---|---|
| `figure_balanced_accuracy` | Gambar utama | Menjawab langsung perbandingan tujuh model pada E1–E4. |
| `figure_accuracy_runtime_tradeoff` | Gambar utama | Menunjukkan bahwa kompleksitas model tidak selalu sepadan dengan kenaikan kinerja. |
| `figure_confusion_matrices` | Gambar utama | Memperlihatkan pola kesalahan model pemenang setiap skenario. |
| `figure_roc_curves` | Gambar utama atau supplementary | Berguna untuk membandingkan kemampuan diskriminasi yang tidak bergantung pada cutoff. |
| `figure_pr_curves` | Supplementary | Melengkapi ROC ketika proporsi kelas tidak seimbang. |
| `figure_loss_curves_E1`–`E4` | Supplementary/deskriptif | Hanya untuk model neural dan berasal dari rerun seed 42. |

## Caption siap adaptasi

**Balanced accuracy.** Comparison of test balanced accuracy across seven classification models under four experimental scenarios. Bars show the mean across ten seeds for stochastic models and the single frozen result for deterministic models. Error bars denote one standard deviation across seeds and are omitted for deterministic models.

**Accuracy–runtime trade-off.** Relationship between test balanced accuracy and median final-model training time measured on the same CPU environment. The horizontal axis uses a symmetric logarithmic scale. Hyperparameter-tuning time is excluded.

**Confusion matrices.** Test-set confusion matrices for the numerically best model in each scenario: Random Forest for E1, Logistic Regression for E2, DCN for E3, and SVM for E4. Random Forest is represented by frozen seed 0, DCN by the prespecified seed 42, and deterministic models by their sole run. High and Low denote Brix classes defined by the scenario-specific threshold.

**ROC curves.** Receiver operating characteristic curves of seven models on the held-out test sets. MLP, DCN, and TabNet use seed 42; Random Forest uses seed 0; deterministic models use their sole frozen run. Values in parentheses are ROC-AUC.

**Precision–recall curves.** Precision–recall curves of seven models on the held-out test sets. The dashed horizontal line denotes positive-class prevalence. Values in parentheses are average precision.

**Training history.** Descriptive training histories of MLP, DCN, and TabNet using the selected configuration and prespecified seed 42. DCN and TabNet show training and validation loss. Because scikit-learn does not expose validation loss for `MLPClassifier`, the MLP panel shows training loss and validation score on separate axes. These reruns are not used to replace the frozen ten-seed performance estimates.

## Catatan interpretasi

- Confusion matrix dan kurva ROC/PR adalah visualisasi satu run representatif; tabel kinerja utama tetap menjadi dasar inferensi karena merangkum sepuluh seed untuk model stokastik.
- Gambar tidak memilih seed terbaik berdasarkan hasil test.
- ROC-AUC dan average precision dihitung dari probabilitas, bukan label setelah cutoff.
- Kurva loss tidak tersedia untuk Logistic Regression, KNN, SVM, dan Random Forest karena model tersebut tidak memiliki proses epoch yang sebanding.

