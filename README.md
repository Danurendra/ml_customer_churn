# UAS Bengkel Koding Data Science — Prediksi Churn Pelanggan

Proyek ini membangun model klasifikasi untuk memprediksi apakah pelanggan akan **churn (1)** atau **tetap aktif (0)** menggunakan dataset Sales & Marketing Customer sebanyak 15.000 baris dan 30 kolom.

## Struktur Folder

```text
UAS_Churn_Customer_Project/
├── data/
│   └── Sales - Marketing customer dataset.csv
├── models/
│   ├── best_churn_model.joblib
│   └── model_metadata.joblib
├── notebooks/
│   └── UAS_Churn_Customer.ipynb
├── outputs/
│   ├── plots/
│   └── tables/
├── src/
│   └── churn_preprocessing.py
├── streamlit_app/
│   └── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## Ringkasan Eksperimen

Proyek menghasilkan 9 model dari 3 kategori dan 3 skenario:

| Skenario | Konvensional | Bagging | Voting |
|---|---|---|---|
| Direct | Logistic Regression | Random Forest | LR + Decision Tree + GaussianNB |
| + Preprocessing | Logistic Regression | Random Forest | LR + Decision Tree + GaussianNB |
| + Tuning + Feature Selection | Logistic Regression | Random Forest | LR + Decision Tree + GaussianNB |

Catatan: pada skenario **Direct**, pipeline hanya memakai adaptor teknis minimal agar scikit-learn dapat membaca missing value dan fitur kategorikal. Pembersihan lengkap seperti date feature engineering, outlier clipping, one-hot encoding, dan scaling dilakukan pada skenario preprocessing.

## Hasil Model

Hasil evaluasi lengkap tersedia di:

```text
outputs/tables/evaluation_results_9_models.csv
```

Model terbaik berdasarkan F1-score adalah:

- **Model 8**
- Kategori: **Bagging - Random Forest**
- Skenario: **Tuning + Feature Selection**
- Accuracy: **0.856**
- Precision: **0.515**
- Recall: **0.996**
- F1-score: **0.679**

## Cara Menjalankan Notebook / Training

```bash
pip install -r requirements.txt
python train_model.py
```

Perintah tersebut akan membuat ulang plot EDA, tabel evaluasi, feature importance, confusion matrix, dan file model `.joblib`.

## Cara Menjalankan Streamlit Lokal

```bash
streamlit run streamlit_app/app.py
```

## Cara Deploy ke Streamlit Cloud

1. Upload seluruh folder proyek ke GitHub.
2. Buka Streamlit Cloud.
3. Pilih repository GitHub proyek.
4. Pada bagian main file path, isi:

```text
streamlit_app/app.py
```

5. Deploy aplikasi.
