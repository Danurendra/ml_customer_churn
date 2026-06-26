# Laporan Ringkas UAS Bengkel Koding Data Science
## Prediksi Churn Pelanggan Sales & Marketing

## 1. Latar Belakang

Proyek ini bertujuan membangun model machine learning untuk memprediksi status churn pelanggan. Target yang digunakan adalah kolom `churn`, dengan nilai 0 untuk pelanggan tetap aktif dan nilai 1 untuk pelanggan yang berhenti menggunakan layanan.

Dataset terdiri dari 15.000 data pelanggan dan 30 kolom. Fitur yang tersedia mencakup data demografi, riwayat transaksi, aktivitas penggunaan layanan, interaksi email, dukungan pelanggan, metode pembayaran, hingga skor kepuasan pelanggan.

## 2. EDA

Hasil eksplorasi awal menunjukkan bahwa dataset memiliki beberapa missing value. Kolom dengan missing value tertinggi adalah:

| Kolom | Missing Value |
|---|---:|
| coupon_code | 40,89% |
| age | 8,00% |
| total_spent | 7,00% |
| gender | 4,92% |
| satisfaction_score | 4,68% |

Distribusi target menunjukkan bahwa data tidak seimbang. Pelanggan dengan churn = 0 berjumlah 12.702 data, sedangkan pelanggan dengan churn = 1 berjumlah 2.298 data. Artinya, mayoritas pelanggan tetap aktif, sementara pelanggan churn hanya sekitar 15,32% dari total data.

Berdasarkan korelasi numerik terhadap target churn, fitur yang cukup berhubungan dengan churn adalah `satisfaction_score`, `total_spent`, dan `support_tickets`. Korelasi `satisfaction_score` dan `total_spent` bernilai negatif terhadap churn, sehingga pelanggan dengan kepuasan dan pengeluaran lebih tinggi cenderung lebih kecil kemungkinan untuk churn. Sebaliknya, `support_tickets` memiliki korelasi positif, sehingga semakin banyak tiket dukungan dapat menunjukkan potensi masalah pelanggan.

## 3. Direct Modeling

Pada skenario direct, model dilatih sebagai baseline tanpa pembersihan lengkap seperti outlier handling, date feature engineering, one-hot encoding, dan scaling. Karena scikit-learn tidak dapat memproses data string dan missing value secara langsung, digunakan adaptor teknis minimal agar model bisa membaca data.

Model direct yang digunakan adalah:

1. Logistic Regression
2. Random Forest
3. Voting Classifier, gabungan Logistic Regression, Decision Tree, dan Gaussian Naive Bayes

## 4. Modeling dengan Preprocessing

Pada skenario preprocessing, dilakukan beberapa tahapan berikut:

1. Menghapus data duplikat.
2. Mengubah fitur tanggal menjadi fitur baru, seperti `customer_tenure_days` dan `days_since_last_purchase`.
3. Menghapus fitur yang kurang relevan, yaitu `customer_id`.
4. Menangani outlier numerik menggunakan IQR clipping.
5. Mengisi missing value numerik dengan median.
6. Mengisi missing value kategorikal dengan modus.
7. Melakukan one-hot encoding pada fitur kategorikal.
8. Melakukan scaling pada fitur numerik setelah train-test split.

## 5. Hyperparameter Tuning dan Feature Selection

Hyperparameter tuning dilakukan menggunakan `RandomizedSearchCV`. Feature selection dilakukan menggunakan `SelectKBest` dengan skor ANOVA F-test. Model yang dituning adalah Logistic Regression, Random Forest, dan Voting Classifier.

Hasil feature importance dari Random Forest menunjukkan fitur paling penting adalah:

| Ranking | Fitur | Importance |
|---:|---|---:|
| 1 | total_spent | 0,2316 |
| 2 | satisfaction_score | 0,2140 |
| 3 | support_tickets | 0,0796 |
| 4 | avg_session_time | 0,0287 |
| 5 | lifetime_value | 0,0278 |
| 6 | marketing_spend_per_user | 0,0278 |
| 7 | pages_per_session | 0,0277 |
| 8 | avg_order_value | 0,0275 |
| 9 | customer_tenure_days | 0,0262 |
| 10 | days_since_last_purchase | 0,0253 |

## 6. Hasil Evaluasi 9 Model

| Model | Skenario | Kategori | Accuracy | Precision | Recall | F1-score |
|---|---|---|---:|---:|---:|---:|
| Model 1 | Direct | Logistic Regression | 0,754 | 0,354 | 0,737 | 0,478 |
| Model 2 | Direct | Random Forest | 0,848 | 0,514 | 0,193 | 0,281 |
| Model 3 | Direct | Voting | 0,854 | 0,518 | 0,735 | 0,607 |
| Model 4 | Preprocessing | Logistic Regression | 0,745 | 0,345 | 0,737 | 0,470 |
| Model 5 | Preprocessing | Random Forest | 0,855 | 0,682 | 0,098 | 0,171 |
| Model 6 | Preprocessing | Voting | 0,845 | 0,496 | 0,733 | 0,591 |
| Model 7 | Tuning + Feature Selection | Logistic Regression | 0,747 | 0,347 | 0,733 | 0,471 |
| Model 8 | Tuning + Feature Selection | Random Forest | 0,856 | 0,515 | 0,996 | 0,679 |
| Model 9 | Tuning + Feature Selection | Voting | 0,841 | 0,488 | 0,735 | 0,587 |

## 7. Model Terbaik

Model terbaik adalah **Model 8**, yaitu **Random Forest dengan hyperparameter tuning dan feature selection**. Model ini dipilih karena memiliki F1-score tertinggi, yaitu 0,679. Selain itu, recall model mencapai 0,996, yang berarti model sangat baik dalam mendeteksi pelanggan yang benar-benar berpotensi churn.

Best parameter Model 8 adalah:

```text
feature_selection__k = 10
model__n_estimators = 80
model__max_depth = 14
model__min_samples_split = 10
model__min_samples_leaf = 4
```

## 8. Deployment

Model terbaik disimpan pada file:

```text
models/best_churn_model.joblib
```

Aplikasi deployment dibuat menggunakan Streamlit pada file:

```text
streamlit_app/app.py
```

Aplikasi berisi form input data pelanggan, proses prediksi, dan tampilan hasil prediksi apakah pelanggan berpotensi churn atau tetap aktif. Untuk menjalankan aplikasi secara lokal, gunakan perintah:

```bash
streamlit run streamlit_app/app.py
```

Setelah seluruh folder proyek diunggah ke GitHub, aplikasi dapat dideploy melalui Streamlit Cloud dengan memilih file utama `streamlit_app/app.py`.
