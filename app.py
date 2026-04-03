from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# baca dataset
df = pd.read_csv('data/disnakertrans-od_15787_jumlah_penduduk_yang_bekerja_berdasarkan_daerah_v3_data.csv')
# rapikan data per tahun
df_clean = df.groupby('tahun')['jumlah_penduduk'].sum().reset_index()

X = df_clean[['tahun']]
Y = df_clean['jumlah_penduduk']

# model
model = LinearRegression()
model.fit(X, Y)

@app.route('/', methods=['GET', 'POST'])
def home():
    hasil = None
    tahun_input = None

    if request.method == 'POST':
        tahun_input = int(request.form['tahun'])
        hasil = int(model.predict([[tahun_input]])[0])

    tahun_list = df_clean['tahun'].tolist()
    jumlah_list = df_clean['jumlah_penduduk'].tolist()

    if tahun_input and hasil:
        tahun_list.append(tahun_input)
        jumlah_list.append(hasil)

    return render_template(
        'index.html',
        hasil=hasil,
        tahun_input=tahun_input,
        tahun_list=tahun_list,
        jumlah_list=jumlah_list
    )

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)