# FinPocket Capstone — Expense Allocation Prediction with Machine Learning

Repositori ini berisi bagian **machine learning** dari proyek capstone **FinPocket** (Bangkit Academy). Model memprediksi alokasi pengeluaran bulanan pengguna — **Bills, Groceries, Transport, Entertainment, Healthcare, Education, Utilities, dan Disposable Income (saving)** — berdasarkan pendapatan (`income`), usia (`age`), dan jumlah tanggungan (`dependents`).

Eksperimen mencakup model **Random Forest** dan **K-Nearest Neighbors (KNN)** yang dioptimasi dengan `GridSearchCV`, lalu didistilasi menjadi model neural network **TensorFlow** yang ringan dan siap dideploy ke perangkat (Keras, TensorFlow Lite, dan TensorFlow.js).

**Teknologi:** Python · scikit-learn · TensorFlow/Keras · TensorFlow Lite · TensorFlow.js · Pandas · NumPy · Matplotlib · Seaborn

## Daftar Isi

- [Dataset](#dataset)
- [Model & Eksperimen](#model--eksperimen)
- [Hasil Evaluasi](#hasil-evaluasi)
- [Artefak Model Siap Deploy](#artefak-model-siap-deploy)
- [Struktur Proyek](#struktur-proyek)
- [Cara Menjalankan](#cara-menjalankan)
- [Catatan](#catatan)

## Dataset

| File | Isi |
| --- | --- |
| `Dataset/data.csv` | Data mentah pengeluaran rumah tangga (20.000 baris, 27 kolom) dalam mata uang **INR** |
| `Dataset/converted_data.csv` | Data hasil konversi ke **IDR** dengan kolom huruf kecil (20.000 baris, 21 kolom), dipakai oleh `Model/Modeling_RandomForrest_FinPocket.ipynb` |
| `bangkit-capstone-convert/data.csv` | Salinan data mentah untuk proses konversi |
| `bangkit-capstone-convert/main.py` | Script konversi & agregasi data mentah → IDR |
| `bangkit-capstone-convert/converted_data.csv` | Hasil konversi lengkap (nominal + persentase, kolom berawalan kapital) |
| `bangkit-capstone-convert/converted_data_amount.csv` | Hasil konversi berupa nominal (amount) per kategori |
| `bangkit-capstone-convert/converted_data_percentage.csv` | Hasil konversi berupa persentase terhadap income per kategori |

### Kolom data mentah

`Income`, `Age`, `Dependents`, `Occupation`, `City_Tier`, `Rent`, `Loan_Repayment`, `Insurance`, `Groceries`, `Transport`, `Eating_Out`, `Entertainment`, `Utilities`, `Healthcare`, `Education`, `Miscellaneous`, `Desired_Savings_Percentage`, `Desired_Savings`, `Disposable_Income`, serta kolom `Potential_Savings_*`.

### Aturan konversi (`bangkit-capstone-convert/main.py`)

- Semua nominal dikonversi dari **INR ke IDR** dengan kurs **1 INR = 187,13 IDR**.
- Kategori pengeluaran digabung menjadi 7 kelompok, lalu ditambah `Disposable_Income` (sisa pendapatan):

| Kategori akhir | Komponen data mentah |
| --- | --- |
| Bills | Rent + Loan_Repayment + Insurance |
| Groceries | Groceries + Eating_Out |
| Transport | Transport |
| Entertainment | Entertainment |
| Healthcare | Healthcare |
| Education | Education |
| Utilities | Utilities + Miscellaneous |
| Disposable_Income | Income − (Bills + Groceries + Transport + Entertainment + Healthcare + Education + Utilities) |

- Setiap kategori juga dihitung persentasenya terhadap income: `(kategori / income) × 100`.

## Model & Eksperimen

| File | Model | Fitur → Target | Keterangan |
| --- | --- | --- | --- |
| `Model/Modeling_RandomForrest.ipynb` | Random Forest Regressor | `Income`, `Age`, `Dependents`, `Income × Age` → 8 kategori pengeluaran | Eksperimen awal + EDA + `GridSearchCV` (5-fold) |
| `Model/Modeling_RandomForrest_FinPocket.ipynb` | Random Forest → TensorFlow Dense NN | `income`, `age`, `dependents` → `bills`, `groceries`, `transport`, `entertainment`, `healthcare`, `education`, `utilities`, `saving` | Distilasi prediksi Random Forest menjadi neural network, lalu ekspor ke `.keras`, `.tflite`, dan TF.js |
| `Modeling_KNeighbors_FinPockets.ipynb` | KNeighborsRegressor | `Income`, `Age`, `Dependents` → 8 kategori pengeluaran | Eksperimen + EDA + `GridSearchCV` (`n_neighbors`, `weights`, `p`) |
| `Modeling_KNeighbors_FinPockets_TF.ipynb` | KNN → TensorFlow Dense NN | `Income`, `Age`, `Dependents` → 8 kategori pengeluaran | Distilasi prediksi KNN menjadi neural network TensorFlow |
| `regression.py` | Linear Regression (baseline) | `Income`, `Dependents` → 7 kategori pengeluaran | Script CLI untuk simulasi rekomendasi alokasi + estimasi saving |

Arsitektur neural network TensorFlow yang dipakai pada Distilasi Random Forest dan KNN:

```text
Input (3 fitur: income, age, dependents)
  └─ Dense(128, relu)
       └─ Dense(64, relu)
            └─ Dense(8)   # 8 target alokasi pengeluaran
```

- Optimizer Adam, loss MSE, metrik MAE, 50 epoch, batch size 32.
- Pada skenario Random Forest, neural network dilatih dengan input yang sudah distandarisasi (`StandardScaler`) dan target berupa prediksi Random Forest.

## Hasil Evaluasi

Angka di bawah disalin dari output notebook (satuan nominal dalam **IDR**).

### 1. Random Forest — eksperimen awal

Parameter terbaik: `n_estimators=500`, `max_depth=10`, `min_samples_split=10`, `min_samples_leaf=1`.

| Data | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Train | 179.883,93 | 419.414,72 | 0,9283 |
| Test | 204.737,24 | 573.400,20 | 0,8888 |

Rata-rata cross-validation (5-fold): **0,8997**.

### 2. Random Forest + Distilasi TensorFlow (FinPocket)

| Model | Data | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Random Forest | Training | 176.435,46 | 405.005,38 | 0,9333 |
| Random Forest | Test | 205.585,42 | 583.683,09 | 0,8868 |
| TensorFlow (distilasi RF) | Training | 76.784,68 | 218.951,83 | 0,9483 |
| TensorFlow (distilasi RF) | Test | 74.892,16 | 287.950,88 | 0,9249 |

Model TensorFlow hasil distilasi Random Forest mencatat error test yang lebih rendah dibanding model Random Forest-nya (MAE 74.892 vs 205.585; R² 0,925 vs 0,887) dengan ukuran model yang jauh lebih kecil dan siap dikonversi ke TFLite/TF.js.

### 3. K-Nearest Neighbors

Parameter terbaik: `n_neighbors=3`, `p=1` (Manhattan), `weights='uniform'`.

| Data | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Train | 158.242,47 | 410.941,56 | 0,9386 |
| Test | 226.805,87 | 630.659,39 | 0,8703 |

Rata-rata cross-validation: **0,8272**.

## Artefak Model Siap Deploy

| File | Sumber | Format Input |
| --- | --- | --- |
| `models/tf_modelasli.keras` | Distilasi Random Forest | `[income, age, dependents]` yang sudah di-standardize (`StandardScaler`) |
| `models/tf_modelasli.tflite` | Distilasi Random Forest | Sama seperti `.keras`, untuk TensorFlow Lite |
| `models/model.zip` | Distilasi Random Forest | Model TensorFlow.js (`model.json` + file bobot `.bin`) untuk deployment web |
| `tf_model.tflite` | Distilasi KNN | `[income, age, dependents]` dalam skala asli (tanpa scaling) |

- **Output**: 8 nilai alokasi dalam IDR dengan urutan  
  `bills, groceries, transport, entertainment, healthcare, education, utilities, saving/disposable income`.
- Saat integrasi ke aplikasi, pastikan preprocessing input sama dengan saat pelatihan (terutama ada/tidaknya `StandardScaler`).

## Struktur Proyek

```text
.
├── Dataset/
│   ├── data.csv                         # Data mentah (INR)
│   └── converted_data.csv               # Data konversi IDR (kolom lowercase)
├── Model/
│   ├── Modeling_RandomForrest.ipynb     # Eksperimen Random Forest
│   └── Modeling_RandomForrest_FinPocket.ipynb  # RF + distilasi TensorFlow
├── Modeling_KNeighbors_FinPockets.ipynb       # Eksperimen KNN
├── Modeling_KNeighbors_FinPockets_TF.ipynb    # KNN + distilasi TensorFlow
├── bangkit-capstone-convert/
│   ├── data.csv
│   ├── main.py                          # Script konversi INR → IDR & agregasi kategori
│   ├── converted_data.csv
│   ├── converted_data_amount.csv
│   └── converted_data_percentage.csv
├── models/
│   ├── tf_modelasli.keras               # Model Keras (distilasi RF)
│   ├── tf_modelasli.tflite              # Model TFLite (distilasi RF)
│   └── model.zip                        # Model TensorFlow.js (distilasi RF)
├── tf_model.tflite                      # Model TFLite (distilasi KNN)
├── regression.py                        # Baseline Linear Regression + simulasi alokasi
└── main.ipynb                           # Kosong (belum digunakan)
```

## Cara Menjalankan

### Prasyarat

- Python 3.10+ (notebook dijalankan di Google Colab)
- Paket: `pandas`, `numpy`, `scikit-learn`, `tensorflow`, `matplotlib`, `seaborn`
- `tensorflowjs` hanya diperlukan untuk ekspor model TensorFlow.js

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn tensorflowjs
```

### 1. Konversi data (opsional)

```bash
cd bangkit-capstone-convert
python main.py
```

Script akan menghasilkan `converted_data.csv`, `converted_data_amount.csv`, dan `converted_data_percentage.csv` di folder yang sama.

### 2. Menjalankan notebook

1. Buka notebook di Jupyter Notebook / Google Colab.
2. Ganti URL dataset pada sel `pd.read_csv(...)` dengan file lokal yang sesuai:
   - `bangkit-capstone-convert/converted_data.csv` untuk notebook yang memakai kolom kapital (`Income`, `Bills`, ..., `Disposable_Income`): `Model/Modeling_RandomForrest.ipynb`, `Modeling_KNeighbors_FinPockets.ipynb`, dan `Modeling_KNeighbors_FinPockets_TF.ipynb`.
   - `Dataset/converted_data.csv` untuk `Model/Modeling_RandomForrest_FinPocket.ipynb` yang memakai kolom huruf kecil (`income`, `bills`, ..., `saving`).
3. Jalankan semua sel secara berurutan. Notebook akan melakukan EDA, training, evaluasi, dan ekspor model.

### 3. Baseline Linear Regression

```bash
python regression.py
```

Script akan meminta input `income` dan jumlah `dependents`, lalu menampilkan rekomendasi alokasi pengeluaran dan estimasi saving. Script ini mengharapkan kolom berawalan kapital, jadi arahkan `load_and_clean_data(...)` ke `bangkit-capstone-convert/converted_data.csv`.

## Catatan

- Notebook memuat dataset dari URL GitHub yang menyertakan token; token tersebut kemungkinan sudah kedaluwarsa. Gunakan file lokal seperti dijelaskan pada bagian [Cara Menjalankan](#cara-menjalankan).
- Angka evaluasi di README berasal dari output notebook yang tersimpan di repositori dan bergantung pada versi library serta kondisi training saat itu.
- Proyek ini dibuat untuk keperluan capstone/Bangkit Academy dan bukan merupakan nasihat keuangan profesional.
