# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Dataset dari file CSV
df = pd.read_csv('data/disnakertrans-od_15787_jumlah_penduduk_yang_bekerja_berdasarkan_daerah_v3_data.csv')

print("5 data pertama:")
print(df.head())
print("\nKolom yang tersedia:", df.columns.tolist())

df_clean = df.groupby('tahun')['jumlah_penduduk'].sum().reset_index()

X = df_clean[['tahun']]
Y = df_clean['jumlah_penduduk']

# %%
# Grafik 1 — Data asli
plt.figure(figsize=(10, 5))
sns.scatterplot(
    x=df_clean['tahun'],
    y=df_clean['jumlah_penduduk'],
    s=100,
    label='Data Aktual'
)
plt.xlabel('Tahun')
plt.ylabel('Jumlah Penduduk Bekerja')
plt.title('Jumlah Penduduk Bekerja per Tahun')
plt.grid(True)
plt.show()

# %%
# Training model
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

# %%
# Grafik 2 — Regresi
plt.figure(figsize=(10, 5))

plt.scatter(
    df_clean['tahun'],
    df_clean['jumlah_penduduk'],
    s=100,
    label='Data Aktual'
)

plt.plot(
    df_clean['tahun'],
    model.predict(X),
    linewidth=2,
    label='Garis Regresi'
)

plt.xlabel('Tahun')
plt.ylabel('Jumlah Penduduk Bekerja')
plt.title('Grafik Prediksi Regresi Linear')
plt.legend()
plt.grid(True)
plt.show()

# %%
# Prediksi masa depan
tahun_depan = pd.DataFrame({'tahun': [2025, 2026, 2027]})
prediksi_depan = model.predict(tahun_depan)

print("\n===== PREDIKSI MASA DEPAN =====")
for tahun, pred in zip([2025, 2026, 2027], prediksi_depan):
    print(f"Tahun {tahun}: {pred:,.0f} orang")
# %%
