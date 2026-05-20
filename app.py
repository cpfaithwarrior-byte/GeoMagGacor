import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px

# ==========================================
# 0. KONFIGURASI TAMPILAN & TEMA ESTETIK
# ==========================================
st.set_page_config(
    page_title="Geomagnetic Analytics Hub",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Kustomisasi CSS untuk mempercantik antarmuka (Style ala Dashboard Profesional)
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 8px; background-color: #1e3a8a; color: white; }
    .stButton>button:hover { background-color: #3b82f6; color: white; }
    h1 { color: #1e3a8a; font-family: 'Helvetica Neue', Arial, sans-serif; font-weight: 700; }
    h2, h3 { color: #0f172a; font-family: 'Helvetica Neue', Arial, sans-serif; }
    .metric-box { background-color: #ffffff; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); border-left: 5px solid #3b82f6; }
    .feature-card { background-color: #f1f5f9; padding: 15px; border-radius: 8px; border-left: 4px solid #1e3a8a; margin-bottom: 10px; }
    .feature-title { font-weight: bold; color: #1e3a8a; margin-bottom: 5px; }
    </style>
""", unsafe_allow_html=True)

# Layout Header Atas
st.title("🌍 Geomagnetic Data Analytics & ML Hub")
st.markdown("---")

# ==========================================
# SIDEBAR UTAMA (NAVIGASI)
# ==========================================
st.sidebar.image("https://img.icons8.com/external-flatart-icons-flat-flatarticons/128/external-earth-space-flatart-icons-flat-flatarticons.png", width=80)
st.sidebar.title("Navigasi Kontrol")
st.sidebar.markdown("Pilih menu analisis di bawah ini:")
menu = st.sidebar.radio(
    "Menu Utama:", 
    [
        "📍 Peta Sebaran Stasiun (Heatmap)", 
        "📊 Eksplorasi & Analisis Grafik Interaktif",
        "🤖 Prediksi Intensitas Total (ML)",
        "🔍 Analisis Terapan & Kasus Geomagnetik"  # <-- MENU BARU KESINGGIRAN
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tips:** Unggah file CSV geomagnetik di bawah ini agar data dapat digunakan secara global di semua menu analisis.")

# File Uploader Global di Sidebar agar data sinkron antar-menu
global_file = st.sidebar.file_uploader("Unggah file data CSV Geomagnetik:", type=["csv"], key="global_data_upload")

# Shared DataFrame Loader
df_global = None
if global_file is not None:
    try:
        df_global = pd.read_csv(global_file)
    except Exception as e:
        st.sidebar.error(f"Gagal memuat file: {e}")

# Info Tambahan Edukasi tetap dipertahankan
with st.sidebar.expander("📚 Domain Aplikasi & Pemanfaatan Data", expanded=False):
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">🔍 Eksplorasi Geofisika</div>
        <p style="font-size: 13px; margin: 0; color: #334155;">Mengidentifikasi struktur batuan bawah permukaan, sesar (patahan), dan potensi cebakan mineral atau migas.</p>
    </div>
    <div class="feature-card">
        <div class="feature-title">🧭 Navigasi Global & Kompas</div>
        <p style="font-size: 13px; margin: 0; color: #334155;">Menjadi acuan dasar kalibrasi arah kompas sistem navigasi drone dan satelit via parameter deklinasi.</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# UTILITY FUNCTION: CACHING MODEL ML
# ==========================================
@st.cache_resource
def inisialisasi_model_aman():
    data_simulasi = pd.DataFrame([
        {"x (nT)": 20000, "y (nT)": -1500, "z (nT)": 40000, "altitude (m)": 100, "intensitas total (nT)": 44700},
        {"x (nT)": 21000, "y (nT)": -1200, "z (nT)": 39000, "altitude (m)": 250, "intensitas total (nT)": 44300},
        {"x (nT)": 19500, "y (nT)": -1800, "z (nT)": 41000, "altitude (m)": 50,  "intensitas total (nT)": 45400},
        {"x (nT)": 20500, "y (nT)": -1400, "z (nT)": 39500, "altitude (m)": 500, "intensitas total (nT)": 44500}
    ])
    X = data_simulasi[["x (nT)", "y (nT)", "z (nT)", "altitude (m)"]]
    y = data_simulasi["intensitas total (nT)"]
    
    model_rf = RandomForestRegressor(n_estimators=10, random_state=42)
    model_rf.fit(X, y)
    return model_rf

# ==========================================
# MENU 1: PETA SEBARAN STASIUN (HEATMAP)
# ==========================================
if menu == "📍 Peta Sebaran Stasiun (Heatmap)":
    st.header("📍 Visualisasi Spasial Densitas Stasiun")
    st.write("Analisis densitas titik observasi atau stasiun geomagnetik global menggunakan pendaran temperatur.")

    df = df_global if df_global is not None else None
    if df is None and global_file is None:
        uploaded_file = st.file_uploader("Unggah file CSV Geomagnetik kamu di sini:", type=["csv"], key="heatmap_upload")
        if uploaded_file is not None:
            try: df = pd.read_csv(uploaded_file)
            except Exception as e: st.error(f"Eror: {e}")

    if df is not None:
        try:
            latitude_col = 'latitude (°)'
            longitude_col = 'longitude (°)'

            if latitude_col in df.columns and longitude_col in df.columns:
                st.success("File CSV berhasil dimuat ke dalam memori dasbor!")
                
                col_stat1, col_stat2, col_stat3 = st.columns(3)
                with col_stat1: st.metric("Total Baris Data", f"{len(df)} baris")
                with col_stat2: st.metric("Jumlah Kolom Terdeteksi", f"{len(df.columns)} kolom")
                with col_stat3: st.metric("Stasiun Unik (Jika Ada)", f"{df['station'].nunique() if 'station' in df.columns else 'N/A'}")

                with st.expander("🔍 Pratinjau 5 Baris Data Pertama"):
                    st.dataframe(df.head(5), use_container_width=True)

                df_clean = df.dropna(subset=[latitude_col, longitude_col])
                heat_data = df_clean[[latitude_col, longitude_col]].values.tolist()

                if heat_data:
                    avg_lat = df_clean[latitude_col].mean()
                    avg_lon = df_clean[longitude_col].mean()
                    st.subheader("🗺️ Peta Densitas Spasial Global")
                    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=2, tiles="OpenStreetMap")
                    HeatMap(data=heat_data, radius=22, blur=15, max_zoom=10).add_to(m)
                    st_folium(m, width="100%", height=550)
                else:
                    st.error("Gagal Merender Peta: Tidak ditemukan koordinat numerik yang valid.")
            else:
                st.error(f"Struktur Kolom Tidak Sesuai. Dasbor membutuhkan kolom '{latitude_col}' dan '{longitude_col}'.")
        except Exception as e:
            st.error(f"Gagal memproses berkas CSV: {e}")

# ==========================================
# MENU 2: EKSPLORASI & ANALISIS GRAFIK INTERAKTIF
# ==========================================
elif menu == "📊 Eksplorasi & Analisis Grafik Interaktif":
    st.header("📊 Automated Multi-Plot Visualizer")
    st.write("Unggah data kamu, pilih jenis grafik, dan dasbor akan langsung membuat visualisasi data secara otomatis tanpa mengubah kode.")

    df = df_global if df_global is not None else None
    if df is None and global_file is None:
        uploaded_file = st.file_uploader("Unggah file CSV Geomagnetik untuk Analisis Statistik:", type=["csv"], key="chart_upload")
        if uploaded_file is not None:
            try: df = pd.read_csv(uploaded_file)
            except Exception as e: st.error(f"Eror: {e}")

    if df is not None:
        try:
            st.success("Dataset berhasil diunggah! Silakan atur konfigurasi grafik di bawah.")
            all_columns = list(df.columns)
            numeric_columns = list(df.select_dtypes(include=['float64', 'int64']).columns)
            
            st.markdown("---")
            col_ctrl1, col_ctrl2 = st.columns([1, 2])
            
            with col_ctrl1:
                st.subheader("⚙️ Setelan Grafik")
                chart_type = st.selectbox(
                    "Pilih Jenis Grafik:",
                    ["Histogram", "Boxplot (Distribusi Outlier)", "Scatter Plot (Korelasi)", "Line Chart (Tren/Waktu)", "Bar Chart (Komparasi)"]
                )
                tampilkan_regresi = False
                if chart_type == "Scatter Plot (Korelasi)":
                    st.markdown("##### 📈 Opsi Tambahan Analisis")
                    tampilkan_regresi = st.checkbox("Tambahkan Garis Regresi Linier (OLS)", value=False)
            
            with col_ctrl2:
                st.subheader("🎯 Parameter Sumbu Data")
                if chart_type in ["Histogram"]:
                    x_axis = st.selectbox("Pilih Variabel (Sumbu X):", numeric_columns)
                    color_var = st.selectbox("Kelompokkan Warna Berdasarkan (Opsional Categorical):", ["Tidak Ada"] + all_columns)
                elif chart_type in ["Boxplot (Distribusi Outlier)"]:
                    y_axis = st.selectbox("Pilih Variabel Numerik (Sumbu Y):", numeric_columns)
                    x_axis = st.selectbox("Kelompokkan Berdasarkan Sumbu X (Misal: Negara/Tahun):", ["Tidak Ada"] + all_columns)
                elif chart_type in ["Scatter Plot (Korelasi)", "Line Chart (Tren/Waktu)"]:
                    col_xy1, col_xy2 = st.columns(2)
                    with col_xy1: x_axis = st.selectbox("Sumbu X:", all_columns)
                    with col_xy2: y_axis = st.selectbox("Sumbu Y (Numerik):", numeric_columns)
                    color_var = st.selectbox("Variabel Pembeda Warna (Opsional):", ["Tidak Ada"] + all_columns)
                elif chart_type in ["Bar Chart (Komparasi)"]:
                    col_xy1, col_xy2 = st.columns(2)
                    with col_xy1: x_axis = st.selectbox("Sumbu X (Kategori/Grup):", all_columns)
                    with col_xy2: y_axis = st.selectbox("Sumbu Y (Nilai Agregat):", numeric_columns)

            st.markdown("---")
            st.subheader(f"📊 Hasil Visualisasi: {chart_type}")
            
            if chart_type == "Histogram":
                fig = px.histogram(df, x=x_axis, color=None if color_var == "Tidak Ada" else color_var, marginal="rug", barmode="overlay", template="plotly_white")
            elif chart_type == "Boxplot (Distribusi Outlier)":
                fig = px.box(df, y=y_axis, x=None if x_axis == "Tidak Ada" else x_axis, color=None if x_axis == "Tidak Ada" else x_axis, points="all", template="plotly_white")
            elif chart_type == "Scatter Plot (Korelasi)":
                fig = px.scatter(df, x=x_axis, y=y_axis, color=None if color_var == "Tidak Ada" else color_var, trendline="ols" if tampilkan_regresi else None, template="plotly_white")
            elif chart_type == "Line Chart (Tren/Waktu)":
                fig = px.line(df.sort_values(by=x_axis), x=x_axis, y=y_axis, color=None if color_var == "Tidak Ada" else color_var, template="plotly_white")
            elif chart_type == "Bar Chart (Komparasi)":
                fig = px.bar(df, x=x_axis, y=y_axis, template="plotly_white", color_discrete_sequence=['#1e3a8a'])

            fig.update_layout(autosize=True, margin=dict(l=40, r=40, t=20, b=40))
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Gagal memproses visualisasi grafik: {e}.")

# ==========================================
# MENU 3: PREDIKSI INTENSITAS TOTAL (ML)
# ==========================================
elif menu == "🤖 Prediksi Intensitas Total (ML)":
    st.header("🤖 Estimasi Nilai Intensitas Total ($F$) via Random Forest")
    st.write("Masukkan nilai komponen vektor geomagnetik lokal hasil pengukuran lapangan.")
    model = inisialisasi_model_aman()
    
    st.markdown('<div class="metric-box">', unsafe_allow_html=True)
    st.subheader("📝 Input Fitur Vektor Pengukuran")
    col1, col2 = st.columns(2)
    with col1:
        x_nT = st.number_input("Nilai Komponen X (Utara) [nT]:", value=20000.0, format="%.2f")
        y_nT = st.number_input("Nilai Komponen Y (Timur) [nT]:", value=-1500.0, format="%.2f")
    with col2:
        z_nT = st.number_input("Nilai Komponen Z (Vertikal) [nT]:", value=40000.0, format="%.2f")
        altitude_m = st.number_input("Ketinggian Posisi Pengamatan (Altitude) [meter]:", value=100.0, format="%.2f")
    st.markdown('</div>', unsafe_allow_html=True)
    
    if st.button("🚀 Hitung Estimasi Nilai", type="primary"):
        input_df = pd.DataFrame([{'x (nT)': x_nT, 'y (nT)': y_nT, 'z (nT)': z_nT, 'altitude (m)': altitude_m}])
        prediction = model.predict(input_df)
        st.markdown("---")
        st.markdown(f"""
            <div style="background-color: #e0f2fe; padding: 25px; border-radius: 12px; border-left: 6px solid #0284c7; text-align: center;">
                <span style="color: #0369a1; font-size: 16px; font-weight: bold;">Hasil Prediksi Intensitas Total (F)</span>
                <h1 style="color: #0369a1; margin: 10px 0 0 0; font-size: 42px;">{prediction[0]:,.2f} nT</h1>
            </div>
        """, unsafe_allow_html=True)
        st.balloons()

# ==========================================
# MENU BARU 4: ANALISIS TERAPAN & KASUS GEOMAGNETIK
# ==========================================
elif menu == "🔍 Analisis Terapan & Kasus Geomagnetik":
    st.header("🔍 Modul Komputasi Aplikasi & Kasus Terapan Geomagnetik")
    st.write("Gunakan modul di bawah ini untuk mengolah data lapangan menjadi parameter fungsional eksplorasi, navigasi, dan mitigasi bencana.")

    if df_global is None:
        st.warning("⚠️ Silakan unggah file data CSV terlebih dahulu melalui tombol unggah di **Sidebar Kiri** untuk mengaktifkan kalkulator modul ini.")
    else:
        df = df_global.copy()
        numeric_cols = list(df.select_dtypes(include=['float64', 'int64']).columns)
        
        tab1, tab2, tab3 = st.tabs(["⚒️ 1. Eksplorasi Geofisika", "🧭 2. Navigasi Global & IGRF", "🌋 3. Mitigasi Bencana & Cuaca Antariksa"])
        
        # ------------------------------------------
        # TAB 1: EKSPLORASI GEOFISIKA (KOREKSI ANOMALI)
        # ------------------------------------------
        with tab1:
            st.subheader("⚒️ Kalkulator Pemetaan Anomali Magnetik")
            st.write("Memisahkan efek medan utama bumi (IGRF) untuk mengisolasi nilai anomali residual akibat variasi batuan/cebakan bawah permukaan.")
            
            col_geo1, col_geo2 = st.columns(2)
            with col_geo1:
                f_obs_col = st.selectbox("Pilih Kolom Intensitas Total Observasi Lapangan (F):", numeric_cols)
            with col_geo2:
                igrf_val = st.number_input("Masukkan Nilai Referensi IGRF Regional Daerah Penelitian (nT):", value=45000.0)
                
            if st.button("Hitung Nilai Anomali Magnetik", type="primary", key="btn_geo"):
                df['Anomali Magnetik (nT)'] = df[f_obs_col] - igrf_val
                st.success("Koreksi IGRF selesai! Variasi nilai anomali merepresentasikan perbedaan suseptibilitas batuan.")
                
                # Visualisasi Profil Anomali
                fig_anomali = px.line(df, y='Anomali Magnetik (nT)', title="Grafik Profil Anomali Magnetik Sepanjang Titik Amat", template="plotly_white")
                fig_anomali.add_hline(y=0, line_dash="dash", line_color="red")
                st.plotly_chart(fig_anomali, use_container_width=True)
                st.dataframe(df[[f_obs_col, 'Anomali Magnetik (nT)']].head(10), use_container_width=True)

        # ------------------------------------------
        # TAB 2: NAVIGASI GLOBAL (SUDUT DEKLINASI & INKLINASI)
        # ------------------------------------------
        with tab2:
            st.subheader("🧭 Estimasi Sudut Kompas & Kalibrasi Navigasi")
            st.write("Menghitung sudut deklinasi ($D$) dan inklinasi ($I$) dari komponen komponen vektor medan untuk koreksi arah utara geografis.")
            
            col_nav1, col_nav2, col_nav3 = st.columns(3)
            with col_nav1:
                x_col = st.selectbox("Pilih Kolom Komponen X (Utara):", [c for c in df.columns if 'x' in c.lower() or c in numeric_cols])
            with col_nav2:
                y_col = st.selectbox("Pilih Kolom Komponen Y (Timur):", [c for c in df.columns if 'y' in c.lower() or c in numeric_cols])
            with col_nav3:
                z_col = st.selectbox("Pilih Kolom Komponen Z (Vertikal):", [c for c in df.columns if 'z' in c.lower() or c in numeric_cols])
                
            if st.button("Ekstrak Parameter Sudut Navigasi", type="primary", key="btn_nav"):
                # Perhitungan trigonometri ke derajat
                df['Deklinasi (D°)'] = np.degrees(np.arctan2(df[y_col], df[x_col]))
                h_comp = np.sqrt(df[x_col]**2 + df[y_col]**2)
                df['Inklinasi (I°)'] = np.degrees(np.arctan2(df[z_col], h_comp))
                
                st.success("Sudut kompas berhasil dihitung berdasarkan vektor magnetik lokal.")
                
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.metric("Rata-rata Koreksi Deklinasi (True North)", f"{df['Deklinasi (D°)'].mean():.4f} °")
                with col_m2:
                    st.metric("Rata-rata Sudut Inklinasi", f"{df['Inklinasi (I°)'].mean():.4f} °")
                    
                fig_nav = px.scatter(df, x='Deklinasi (D°)', y='Inklinasi (I°)', title="Pola Distribusi Arah Deklinasi vs Inklinasi Titik Navigasi", template="plotly_white")
                st.plotly_chart(fig_nav, use_container_width=True)

        # ------------------------------------------
        # TAB 3: MITIGASI BENCANA & BADAI GEOMAGNETIK
        # ------------------------------------------
        with tab3:
            st.subheader("🌋 Sistem Deteksi Anomali Kerak Bumi & Badai Antariksa")
            st.write("Menggunakan algoritma deteksi statistik batas pencilan (*Z-score*) untuk mengidentifikasi anomali akibat badai matahari ekstrem atau efek termodemagnetisasi gunung api.")
            
            target_anomaly = st.selectbox("Pilih Komponen Utama Pengamatan Kontinu (misal Z atau F):", numeric_cols)
            threshold_z = st.slider("Atur Sensitivitas Ambang Batas Deteksi (Z-Score):", 1.5, 4.0, 3.0, step=0.5)
            
            if st.button("Jalankan Pemindaian Gangguan Ekstrem", type="primary", key="btn_mitigasi"):
                mean_val = df[target_anomaly].mean()
                std_val = df[target_anomaly].std()
                
                # Hitung Z-Score induksi
                df['Z-Score'] = (df[target_anomaly] - mean_val) / std_val
                df['Status Gangguan'] = np.where(df['Z-Score'].abs() > threshold_z, "⚠️ Gangguan/Badai Terdeteksi", "✅ Kondisi Normal")
                
                total_anomali = (df['Status Gangguan'] == "⚠️ Gangguan/Badai Terdeteksi").sum()
                
                if total_anomali > 0:
                    st.error(f"Terdeteksi {total_anomali} titik pancilan ekstrem yang berada di luar ambang batas statistik normal!")
                else:
                    st.success("Aman! Tidak ditemukan anomali radikal di sepanjang rekaman data saat ini.")
                    
                fig_storm = px.scatter(df, y=target_anomaly, color='Status Gangguan', 
                                       color_discrete_map={"✅ Kondisi Normal": "#10b981", "⚠️ Gangguan/Badai Terdeteksi": "#ef4444"},
                                       title="Grafik Pemantauan Amplitudo Sinyal Terhadap Batas Bahaya", template="plotly_white")
                st.plotly_chart(fig_storm, use_container_width=True)
