import os
import requests
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Konfigurasi halaman Streamlit
st.set_page_config(page_title="Machine Learning App", layout="wide")
st.title("🛡️ Aplikasi Deteksi Serangan (Machine Learning)")

def download_dataset():
    url = "https://data.mendeley.com/public-files/datasets/7m58kxs742/files/4d57de6a-a140-4607-bf38-146899f1a723/file_downloaded"
    file_name = "Preprocessed_Balanced_dataset.csv"
    
    if not os.path.exists(file_name):
        with st.spinner("Mengunduh dataset dari Mendeley Data (Ukuran file besar, mohon tunggu)..."):
            response = requests.get(url)
            if response.status_code == 200:
                with open(file_name, "wb") as f:
                    f.write(response.content)
                st.success("Dataset berhasil diunduh!")
            else:
                st.error("Gagal mengunduh dataset.")
                return None
    return file_name

# 1. Ambil Data Master untuk Training
file_name = download_dataset()

if file_name:
    # Membaca dataset
    @st.cache_data # Menghindari load ulang data yang berat setiap kali web di-refresh
    def load_data(path):
        return pd.read_csv(path)
    
    df = load_data(file_name)
    
    # Menampilkan Informasi Dataset di Streamlit
    st.header("📋 Eksplorasi Data (EDA)")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Ukuran Dataset:** {df.shape[0]} baris, {df.shape[1]} kolom")
    
    st.subheader("5 Data Pertama:")
    st.dataframe(df.head()) # Memunculkan tabel interaktif di Streamlit

    # Drop kolom teks kategorikal agar aman diproses model
    if 'Attack_sub_category' in df.columns:
        df = df.drop(columns=['Attack_sub_category'])

    # Memisahkan Input (X) dan Target (y)
    X = df.drop(columns=['Attack_Category', 'Label']) 
    y = df['Attack_Category']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # 2. Bangun & Latih Pipeline
    st.header("⚙️ Proses Pelatihan Model")
    
    # Tombol untuk mulai training agar aplikasi tidak langsung hang saat dibuka
    if st.button("Mulai Latih Model Random Forest"):
        with st.spinner("Sedang melatih model (proses ini memakan waktu beberapa menit)..."):
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1))
            ])
            pipeline.fit(X_train, y_train)
            st.success("Model Berhasil Dilatih!")
            
            # Evaluasi Model
            st.header("📊 Evaluasi Model")
            y_pred = pipeline.predict(X_test)
            
            st.subheader("Classification Report:")
            # Menampilkan teks laporan klasifikasi dalam format code block agar rapi
            st.text(classification_report(y_test, y_pred))

            # Menampilkan Confusion Matrix
            st.subheader("Confusion Matrix Visualisasi:")
            fig, ax = plt.subplots()
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(cmap=plt.cm.Blues, ax=ax)
            st.pyplot(fig) # Memunculkan grafik matplotlib ke web Streamlit

            # =========================================================================
            # SIMULASI PREDIKSI DATA BARU
            # =========================================================================
            st.header("🔮 Hasil Prediksi Data Baru")
            
            # Simulasi mengambil data baru dari dataset asli
            data_baru = df.sample(5, random_state=10)
            
            # Ambil daftar nama kolom asli (fitur wajib)
            fitur_wajib = X.columns.tolist()

            # Filter data_baru agar kolomnya sesuai
            data_baru_terfilter = data_baru[fitur_wajib]

            # Melakukan prediksi
            hasil = pipeline.predict(data_baru_terfilter)
            
            # Menampilkan hasil prediksi ke halaman web
            st.write("Data Baru yang diuji (5 Sampel):")
            st.dataframe(data_baru_terfilter)
            st.write("**Hasil Prediksi Kategori Serangan:**")
            st.write(hasil)