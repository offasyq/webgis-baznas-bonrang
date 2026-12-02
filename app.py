import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Prototype lokal: semua data dibuat secara sintetis, bukan data BAZNAS.
REGIONS = {'Bontang Utara': ['Bontang Baru', 'Bontang Kuala', 'Gunung Elai', 'Guntung', 'Lok Tuan', 'Api-Api'],
           'Bontang Selatan': ['Berbas Pantai', 'Berbas Tengah', 'Bontang Lestari', 'Satimpo', 'Tanjung Laut', 'Tanjung Laut Indah'],
           'Bontang Barat': ['Belimbing', 'Gunung Telihan', 'Kanaan']}
COLORS = ['#16805d','#d4a044','#477fb5','#a66db2','#d77e65','#547c87','#8f9845','#a95674']
FEATURES = ['Frekuensi', 'Total Nominal', 'Jumlah Program', 'Interval (hari)']
START, END = pd.Timestamp('2025-01-01'), pd.Timestamp('2025-12-31')
DAYS = (END - START).days + 1


def demo_data():
    rng = np.random.default_rng(42)
    rows = []
    programs = ['Pendidikan', 'Kesehatan', 'Kemanusiaan', 'Ekonomi', 'Dakwah']
    areas = [(k, v) for k, vs in REGIONS.items() for v in vs]
    for i in range(1, 301):
        p = rng.choice(3, p=[.45, .35, .20])
        n = int(rng.integers(1, 3) if p == 0 else rng.integers(3, 6) if p == 1 else rng.integers(6, 11))
        area = areas[int(rng.integers(len(areas)))]
        dates = sorted(rng.choice(DAYS, n, replace=False))
        ashnaf = rng.choice(['Fakir', 'Miskin', 'Fisabilillah'])
        pool = rng.choice(programs, size=min(5, p+1), replace=False)
        for j, day in enumerate(dates):
            amount = int(rng.integers(3, 9) if p == 0 else rng.integers(6, 16) if p == 1 else rng.integers(12, 31)) * 100000
            rows.append([f'T{i:04d}-{j+1:02d}', START+pd.Timedelta(days=int(day)), f'DEMO-{i:04d}',
                         f'Penerima {i:03d}', area[0], area[1] if i % 23 else None,
                         rng.choice(pool), ashnaf, amount, '701'])
    df = pd.DataFrame(rows, columns=['No Transaksi','Tanggal','NRM','Nama','Kecamatan','Kelurahan','Program','Ashnaf','Nominal','Sumber'])
    duplicates = df.sample(frac=.3, random_state=42).assign(Sumber='702')
    return pd.concat([df, duplicates], ignore_index=True)


def prepare(raw):
    clean = raw.drop_duplicates('No Transaksi').copy()
    clean['Kelurahan'] = clean['Kelurahan'].fillna('Belum terverifikasi')
    clean = clean.sort_values(['NRM','Tanggal'])
    grouped = clean.groupby('NRM', sort=True)
    result = grouped.agg(Nama=('Nama','first'), Kecamatan=('Kecamatan','first'), Kelurahan=('Kelurahan','first'),
                         Ashnaf=('Ashnaf','first'), Frekuensi=('No Transaksi','size'),
                         **{'Total Nominal':('Nominal','sum'), 'Jumlah Program':('Program','nunique')}).reset_index()
    gaps = grouped['Tanggal'].agg(lambda s: s.diff().dt.days.mean() if len(s)>1 else DAYS)
    result['Interval (hari)'] = result['NRM'].map(gaps)
    transformed = result[FEATURES].astype(float).copy()
    transformed['Total Nominal'] = np.log(transformed['Total Nominal'])
    X = StandardScaler().fit_transform(transformed)
    return clean, result, X


def membership(X, centers, m=2):
    d = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
    weights = np.maximum(d, 1e-12)**(-2/(m-1))
    u = weights / weights.sum(axis=1, keepdims=True)
    zero = d <= 1e-12
    mask = zero.any(axis=1)
    u[mask] = zero[mask] / zero[mask].sum(axis=1, keepdims=True)
    return u


def fcm(X, u0, m=2, tol=1e-5, maxiter=300):
    # Gunakan library yang ditetapkan proposal bila tersedia.
    try:
        from skfuzzy.cluster import cmeans
    except ImportError:
        # Cadangan NumPy untuk lingkungan tanpa scikit-fuzzy.
        u = u0.copy()
        for i in range(1, maxiter+1):
            w = u**m
            centers = (w.T @ X) / w.sum(axis=0)[:, None]
            new = membership(X, centers, m)
            delta = np.linalg.norm(new-u)
            u = new
            if delta < tol:
                break
        return centers, u, i, delta < tol
    centers, u, _, _, _, iterations, _ = cmeans(X.T, u0.shape[1], m, tol, maxiter, init=u0.T)
    return centers, u.T, iterations, iterations < maxiter


def metrics(X, centers, u, iterations, converged):
    labels = u.argmax(axis=1)
    n, k = u.shape
    sq = ((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
    between = ((centers[:,None,:]-centers[None,:,:])**2).sum(axis=2)
    np.fill_diagonal(between, np.inf)
    minimum = between.min()
    return {'Silhouette': silhouette_score(X, labels) if 1 < len(np.unique(labels)) < n else np.nan,
            'FPC': (u**2).sum()/n, 'Xie-Beni': ((u**2)*sq).sum()/(n*minimum) if minimum>1e-12 else np.inf,
            'Iterasi': iterations, 'Konvergen': 'Ya' if converged else 'Belum'}


def experiment(X, k):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    c, u, it, ok = fcm(X, membership(X, km.cluster_centers_))
    records = [{'Metode':'K-Means + FCM', 'Seed':42, **metrics(X,c,u,it,ok)}]
    for seed in range(5):
        init = np.random.default_rng(seed).dirichlet(np.ones(k), size=len(X))
        cr, ur, ir, status = fcm(X,init)
        records.append({'Metode':'FCM Random','Seed':seed,**metrics(X,cr,ur,ir,status)})
    return u, pd.DataFrame(records)


def rupiah(value):
    return 'Rp ' + f'{value:,.0f}'.replace(',', '.')


def main():
    st.set_page_config(page_title='BAZNAS | Analitik Mustahik', page_icon='📊', layout='wide')
    st.markdown('''<style>
    .block-container {padding-top: 2rem; max-width: 1500px;}
    [data-testid="stSidebar"] {background: #114b39;}
    [data-testid="stSidebar"] * {color: #f5f8f6;}
    [data-testid="stSidebar"] [data-baseweb="select"] * {color: #15281f;}
    [data-testid="stMetric"] {border: 1px solid #b8c9c0; border-radius: 12px; padding: 15px;}
    </style>''', unsafe_allow_html=True)
    @st.cache_data
    def load_demo():
        raw = demo_data()
        clean, result, X = prepare(raw)
        scores = []
        for k in range(2,9):
            model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
            scores.append({'k':k, 'WCSS':model.inertia_, 'Silhouette':silhouette_score(X, model.labels_)})
        return raw, clean, result, X, pd.DataFrame(scores)
    @st.cache_data
    def run_model(X, k):
        return experiment(X,k)
    raw, clean, base, X, scores = load_demo()
    best = int(scores.loc[scores['Silhouette'].idxmax(),'k'])
    st.sidebar.title('BAZNAS Bontang')
    st.sidebar.caption('CAPSTONE PROJECT • SCIENTIFIC METHOD')
    menu = st.sidebar.radio('Navigasi', ['Dashboard','Dataset','Preprocessing & EDA','Feature Engineering','Clustering','Evaluasi Model','Profil Cluster','Verifikasi Mustahik','Sebaran Wilayah'])
    st.sidebar.divider()
    k = st.sidebar.selectbox('Jumlah cluster (k)', list(range(2,9)), index=best-2)
    threshold = st.sidebar.slider('Ambang verifikasi', 0.4, 0.9, 0.6, 0.05)
    st.sidebar.caption('m = 2 • Maks. iterasi 300 • Toleransi 1e-5')
    u, evaluation = run_model(X,k)
    labels = [f'C{i+1}' for i in range(k)]
    color_map = dict(zip(labels,COLORS))
    result = base.copy()
    result['Cluster'] = np.array(labels)[u.argmax(axis=1)]
    result['Keanggotaan maksimum'] = u.max(axis=1)
    result['Status'] = np.where(u.max(axis=1)<threshold,'Perlu verifikasi','Keanggotaan tegas')
    for j, name in enumerate(labels):
        result[name] = u[:,j]
    st.title(menu if menu!='Dashboard' else 'Dashboard Analisis Penerima Manfaat')
    st.caption('K-Means + Fuzzy C-Means | BAZNAS Kota Bontang')
    st.info('PROTOTYPE — Seluruh transaksi dan hasil eksperimen berasal dari data sintetis, bukan data resmi BAZNAS. Periode simulasi: Jan–Des 2025.')
    if menu == 'Dashboard':
        a,b,c,d=st.columns(4)
        a.metric('Penerima unik',len(result)); b.metric('Total bantuan simulasi',rupiah(clean.Nominal.sum()))
        c.metric('Jumlah cluster',k); d.metric('Perlu verifikasi',int((result.Status=='Perlu verifikasi').sum()))
        st.divider()
        left,right=st.columns(2)
        counts=result.Cluster.value_counts().reindex(labels,fill_value=0).rename_axis('Cluster').reset_index(name='Jumlah')
        left.plotly_chart(px.pie(counts,names='Cluster',values='Jumlah',hole=.58,color='Cluster',color_discrete_map=color_map,title='Distribusi cluster'),use_container_width=True)
        region=result.groupby(['Kecamatan','Cluster']).size().reset_index(name='Jumlah')
        right.plotly_chart(px.bar(region,x='Kecamatan',y='Jumlah',color='Cluster',color_discrete_map=color_map,title='Sebaran penerima per kecamatan'),use_container_width=True)
        st.subheader('Ringkasan evaluasi model')
        a,b,c=st.columns(3)
        a.metric('Silhouette',f"{evaluation.iloc[0]['Silhouette']:.3f}")
        b.metric('FPC',f"{evaluation.iloc[0]['FPC']:.3f}")
        c.metric('Xie-Beni',f"{evaluation.iloc[0]['Xie-Beni']:.3f}")
        st.caption('Hasil dihitung langsung dari data sintetis. Bukan ukuran akurasi kelayakan zakat.')
    elif menu == 'Dataset':
        st.subheader('Dataset transaksi simulasi 701 dan 702')
        st.dataframe(raw, use_container_width=True, hide_index=True)
        st.download_button('Unduh CSV simulasi',raw.to_csv(index=False),'simulasi_simba.csv','text/csv')
        st.caption('Impor data asli belum diaktifkan: format dan struktur basis data perlu disepakati bersama EPD.')
    elif menu == 'Preprocessing & EDA':
        a,b,c=st.columns(3)
        a.metric('Baris awal',len(raw)); b.metric('Duplikat transaksi',len(raw)-len(clean)); c.metric('Transaksi unik',len(clean))
        st.write('Penerima dengan kelurahan belum terverifikasi:',int((result.Kelurahan=='Belum terverifikasi').sum()))
        st.dataframe(clean,use_container_width=True,hide_index=True)
        a,b=st.columns(2)
        a.plotly_chart(px.histogram(result,x='Frekuensi',title='Distribusi frekuensi'),use_container_width=True)
        b.plotly_chart(px.histogram(result,x='Total Nominal',title='Distribusi nominal'),use_container_width=True)
    elif menu == 'Feature Engineering':
        st.write('Empat fitur: frekuensi transaksi, total nominal, jumlah program berbeda, dan rata-rata interval antar penerimaan. Penerima satu kali diberi interval sepanjang periode simulasi.')
        st.dataframe(result[['NRM']+FEATURES],use_container_width=True,hide_index=True)
        st.subheader('Transformasi log nominal + normalisasi Z-score')
        st.dataframe(pd.DataFrame(X,columns=FEATURES).assign(NRM=result.NRM),use_container_width=True,hide_index=True)
    elif menu == 'Clustering':
        st.write(f'K-Means diuji pada k = 2–8. Rekomendasi awal berdasarkan Silhouette tertinggi: **k = {best}**. Konfirmasi melalui grafik Elbow. Model yang sedang ditampilkan: **k = {k}**.')
        a,b=st.columns(2)
        a.plotly_chart(px.line(scores,x='k',y='WCSS',markers=True,title='Elbow / WCSS'),use_container_width=True)
        b.plotly_chart(px.line(scores,x='k',y='Silhouette',markers=True,title='Silhouette K-Means'),use_container_width=True)
        xy=PCA(n_components=2).fit_transform(X)
        points=result.assign(PC1=xy[:,0],PC2=xy[:,1])
        st.plotly_chart(px.scatter(points,x='PC1',y='PC2',color='Cluster',color_discrete_map=color_map,hover_data=['NRM','Keanggotaan maksimum'],title='Visualisasi FCM (PCA 2D)'),use_container_width=True)
        st.caption('PCA hanya untuk visualisasi, bukan pengganti empat fitur clustering.')
    elif menu == 'Evaluasi Model':
        st.write('Perbandingan pada fitur dan parameter FCM yang sama. FCM acak diuji dengan lima seed.')
        st.dataframe(evaluation,use_container_width=True,hide_index=True)
        st.subheader('Rata-rata hasil per metode')
        st.dataframe(evaluation.groupby('Metode')[['Silhouette','FPC','Xie-Beni','Iterasi']].mean(),use_container_width=True)
        st.caption('Silhouette dan FPC lebih tinggi umumnya lebih baik; Xie-Beni lebih rendah lebih baik. Jumlah iterasi hanya dibandingkan untuk tahap FCM. Keunggulan metode belum dapat disimpulkan dari data simulasi.')
    elif menu == 'Profil Cluster':
        profile=result.groupby('Cluster')[FEATURES].mean().join(result.groupby('Cluster').size().rename('Jumlah Anggota'))
        st.dataframe(profile.round(2),use_container_width=True)
        st.caption('Nama deskriptif cluster ditetapkan setelah analisis data sebenarnya; label C1, C2, dan seterusnya bukan peringkat prioritas bantuan.')
        st.plotly_chart(px.bar(profile.reset_index(),x='Cluster',y='Jumlah Anggota',color='Cluster',color_discrete_map=color_map),use_container_width=True)
    elif menu == 'Verifikasi Mustahik':
        flagged=result[result.Status=='Perlu verifikasi'].sort_values('Keanggotaan maksimum')
        st.metric('Perlu verifikasi',len(flagged))
        only=st.checkbox('Tampilkan hanya penerima yang perlu verifikasi',value=True)
        show=flagged if only else result
        st.dataframe(show[['NRM','Nama','Kelurahan','Cluster']+labels+['Keanggotaan maksimum','Status']],use_container_width=True,hide_index=True)
        st.download_button('Unduh daftar simulasi',show.to_csv(index=False),'verifikasi_simulasi.csv','text/csv')
        st.caption('Ambang dapat diubah di sidebar. Nilai membership bukan probabilitas kemiskinan.')
    else:
        area=st.selectbox('Kecamatan',['Semua']+list(REGIONS))
        sub=result if area=='Semua' else result[result.Kecamatan==area]
        summary=sub.groupby(['Kelurahan','Cluster']).size().reset_index(name='Jumlah')
        st.plotly_chart(px.bar(summary,x='Kelurahan',y='Jumlah',color='Cluster',color_discrete_map=color_map),use_container_width=True)
        st.dataframe(summary,use_container_width=True,hide_index=True)
        st.warning('Choropleth Map belum dibuat. Diperlukan batas administrasi GeoJSON/PostGIS yang valid dari tim EPD. Alamat belum lengkap tidak dipetakan ke kelurahan tertentu.')
    st.divider()
    st.caption('Prototype SM • Data sintetis • Belum terhubung dengan SIMBA atau database EPD • Belum untuk keputusan penyaluran zakat')

if __name__ == '__main__':
    main()
