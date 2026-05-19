import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

st.set_page_config(page_title="Smart Crop Recommendation System", layout="wide", page_icon="🌾")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.5rem; }
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0f2d1a, #1a4a2e);
    border: 1px solid #2d6a3f;
    border-radius: 10px;
    padding: 14px 18px;
}
</style>
""", unsafe_allow_html=True)

# ── DATA ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    D = "./content/agri_data"
    df = pd.read_csv(f"{D}/master_crop_df.csv")
    try:
        soil_df = pd.read_csv(f"{D}/soil_district_df.csv")
    except FileNotFoundError:
        soil_df = pd.DataFrame()
    try:
        rec_df = pd.read_csv(f"{D}/Crop_recommendation.csv")
    except FileNotFoundError:
        rec_df = pd.DataFrame()
    try:
        yield_df = pd.read_csv(f"{D}/crop_yield.csv")
    except FileNotFoundError:
        yield_df = pd.DataFrame()
    return df, soil_df, rec_df, yield_df

@st.cache_resource
def train_model(_rec_df):
    feats = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    le = LabelEncoder()
    y = le.fit_transform(_rec_df['label'])
    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(_rec_df[feats], y)
    return clf, le, feats

@st.cache_data
def get_profiles(_rec_df):
    return _rec_df.groupby('label')[['N','P','K','temperature','humidity','ph','rainfall']].median().reset_index()

@st.cache_data
def run_kmeans(_df, k):
    cols = [c for c in ['N_mean','P_mean','K_mean','temperature','humidity','ph','rainfall'] if c in _df.columns]
    data = _df[['crop'] + cols].dropna().copy()
    Xs = StandardScaler().fit_transform(data[cols])
    data['Cluster'] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
    pc = PCA(n_components=2).fit_transform(Xs)
    data['PC1'], data['PC2'] = pc[:, 0], pc[:, 1]
    data['Cluster'] = data['Cluster'].apply(lambda x: f"Cluster {x+1}")
    return data, cols

df, soil_df, rec_df, yield_df = load_data()
model, le, feat_cols, profiles = None, None, [], pd.DataFrame()
if not rec_df.empty:
    model, le, feat_cols = train_model(rec_df)
    profiles = get_profiles(rec_df)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.title("🌾 Smart Crop System")
st.sidebar.caption("Data Mining & ML-Powered Agriculture — NIE Mysore")
st.sidebar.divider()
st.sidebar.markdown("**Key Objectives**\n- Predict best crop from soil & climate\n- Recommend fertilizers\n- Plan crop rotation\n- Cluster similar agricultural regions\n- Analyse yield trends")

# ── HEADER + KPIs ─────────────────────────────────────────────────────────────
st.title("🌾 Smart Crop Recommendation System")
st.caption("Data Mining & Machine Learning for Intelligent Agriculture")

k1, k2, k3, k4 = st.columns(4)
k1.metric("🌱 Crops in Model", len(df['crop'].dropna().unique()))
top = df.dropna(subset=['avg_yield']).nlargest(1, 'avg_yield').iloc[0]
k2.metric("🏆 Highest Yielding", top['crop'].title(), f"{top['avg_yield']:.0f} kg/ha")
k3.metric("🤖 ML Training Samples", f"{len(rec_df):,}" if not rec_df.empty else "N/A")
k4.metric("📊 Yield Records", f"{len(yield_df):,}" if not yield_df.empty else "N/A")

st.divider()

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🌾 Crop Recommender",
    "🧪 Fertilizer Advisor",
    "🔄 Crop Rotation",
    "🔵 Region Clustering",
    "📈 Yield & Production",
    "🌱 Crop Requirements",
    "🗺️ District Soil Map",
])

# ── TAB 1: CROP RECOMMENDER ───────────────────────────────────────────────────
with tab1:
    st.header("🌾 ML-Based Crop Recommender")
    st.markdown("Enter your **soil and climate conditions**. A Random Forest model trained on **2,200 samples** predicts the best crop with confidence scores.")

    if model is None:
        st.error("Crop_recommendation.csv not found.")
    else:
        cl, cr = st.columns(2)
        with cl:
            st.subheader("🪨 Soil Parameters")
            n_v  = st.slider("Nitrogen (N) mg/kg",      0,   150,  60)
            p_v  = st.slider("Phosphorous (P) mg/kg",   0,   150,  60)
            k_v  = st.slider("Potassium (K) mg/kg",     0,   210,  40)
            ph_v = st.slider("pH Level",               3.0, 10.0, 6.5, step=0.1)
        with cr:
            st.subheader("🌤️ Climate Parameters")
            temp_v = st.slider("Temperature (°C)",  5.0,  50.0, 25.0, step=0.5)
            hum_v  = st.slider("Humidity (%)",     10.0, 100.0, 70.0, step=0.5)
            rain_v = st.slider("Rainfall (mm)",    20.0, 300.0,100.0, step=1.0)

        inp   = np.array([[n_v, p_v, k_v, temp_v, hum_v, ph_v, rain_v]])
        probs = model.predict_proba(inp)[0]
        top3  = sorted(enumerate(probs), key=lambda x: -x[1])[:3]
        top3  = [(le.classes_[i], p * 100) for i, p in top3]

        st.divider()
        st.subheader("🏆 Top Predicted Crops")
        m1, m2, m3 = st.columns(3)
        for col, medal, (crop, conf) in zip([m1, m2, m3], ["🥇","🥈","🥉"], top3):
            col.metric(f"{medal} {crop.title()}", f"{conf:.1f}% confidence")

        best = top3[0][0]
        if not profiles.empty and best in profiles['label'].values:
            st.subheader(f"📡 Your Input vs Ideal Profile — **{best.title()}**")
            ideal  = profiles[profiles['label'] == best].iloc[0]
            maxv   = [150, 150, 210, 50, 100, 10, 300]
            rlabels = ['N', 'P', 'K', 'Temp', 'Humidity', 'pH', 'Rainfall']
            u_vals = [n_v/maxv[0], p_v/maxv[1], k_v/maxv[2], temp_v/maxv[3], hum_v/maxv[4], ph_v/maxv[5], rain_v/maxv[6]]
            i_vals = [ideal['N']/maxv[0], ideal['P']/maxv[1], ideal['K']/maxv[2],
                      ideal['temperature']/maxv[3], ideal['humidity']/maxv[4], ideal['ph']/maxv[5], ideal['rainfall']/maxv[6]]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(r=u_vals+[u_vals[0]], theta=rlabels+[rlabels[0]],
                fill='toself', name='Your Input', line_color='#4ade80'))
            fig_r.add_trace(go.Scatterpolar(r=i_vals+[i_vals[0]], theta=rlabels+[rlabels[0]],
                fill='toself', name=f'Ideal ({best.title()})', line_color='#60a5fa', opacity=0.6))
            fig_r.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), height=420)
            st.plotly_chart(fig_r, use_container_width=True)

        st.subheader("🔍 Feature Importance")
        imp_df = pd.DataFrame({'Feature': feat_cols, 'Importance': model.feature_importances_}).sort_values('Importance')
        fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                         color='Importance', color_continuous_scale='Greens',
                         title="Which factors matter most for crop prediction?")
        fig_imp.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig_imp, use_container_width=True)

# ── TAB 2: FERTILIZER ADVISOR ─────────────────────────────────────────────────
with tab2:
    st.header("🧪 Fertilizer Advisor")
    st.markdown("Select a crop to see the **recommended fertilizer and NPK requirements**. Enter current soil levels to identify nutrient deficiencies.")

    sel_crop = st.selectbox("Select Crop:", sorted(df['crop'].dropna().unique()), key="fert_crop")
    row = df[df['crop'] == sel_crop].iloc[0]

    fa1, fa2, fa3 = st.columns(3)
    fa1.metric("🌿 Recommended Fertilizer", str(row.get('fertilizer_name','N/A')).title())
    fa2.metric("🪨 Best Soil Type",          str(row.get('soil_type','N/A')).title())
    fa3.metric("💧 Moisture Required",        f"{row.get('fert_moisture', 0):.1f}%")

    req_n = row.get('fert_nitrogen', 0)
    req_p = row.get('fert_phosphorous', 0)
    req_k = row.get('fert_potassium', 0)

    st.subheader("Required NPK in Fertilizer")
    fig_npk = px.bar(
        pd.DataFrame({'Nutrient': ['Nitrogen (N)', 'Phosphorous (P)', 'Potassium (K)'],
                      'Amount':   [req_n, req_p, req_k]}),
        x='Nutrient', y='Amount', color='Nutrient',
        color_discrete_sequence=['#4ade80','#60a5fa','#f97316'])
    fig_npk.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_npk, use_container_width=True)

    st.subheader("🔬 Soil Nutrient Gap Analysis")
    st.caption("Enter your current soil levels to see what needs to be corrected.")
    g1, g2, g3 = st.columns(3)
    ideal_n = float(row.get('N_mean', 50))
    ideal_p = float(row.get('P_mean', 50))
    ideal_k = float(row.get('K_mean', 50))
    cur_n = g1.number_input("Current N (mg/kg)", 0.0, 200.0, round(ideal_n * 0.8, 1))
    cur_p = g2.number_input("Current P (mg/kg)", 0.0, 200.0, round(ideal_p * 0.8, 1))
    cur_k = g3.number_input("Current K (mg/kg)", 0.0, 250.0, round(ideal_k * 0.8, 1))

    gaps = pd.DataFrame({
        'Nutrient': ['Nitrogen (N)', 'Phosphorous (P)', 'Potassium (K)'],
        'Current':  [cur_n, cur_p, cur_k],
        'Ideal':    [ideal_n, ideal_p, ideal_k],
    })
    fig_gap = go.Figure()
    fig_gap.add_trace(go.Bar(name='Current Soil',      x=gaps['Nutrient'], y=gaps['Current'], marker_color='#94a3b8'))
    fig_gap.add_trace(go.Bar(name='Ideal for Crop', x=gaps['Nutrient'], y=gaps['Ideal'],   marker_color='#4ade80'))
    fig_gap.update_layout(barmode='group', title="Current vs Ideal Soil Nutrients", height=360)
    st.plotly_chart(fig_gap, use_container_width=True)

    st.subheader("💡 Recommendations")
    for _, r in gaps.iterrows():
        gap = r['Ideal'] - r['Current']
        if gap > 5:
            st.warning(f"⚠️ **{r['Nutrient']}** deficient by **{gap:.1f} mg/kg** — increase fertilizer application.")
        elif gap < -5:
            st.info(f"ℹ️ **{r['Nutrient']}** excess by **{abs(gap):.1f} mg/kg** — reduce application to avoid toxicity.")
        else:
            st.success(f"✅ **{r['Nutrient']}** is within ideal range.")

# ── TAB 3: CROP ROTATION ─────────────────────────────────────────────────────
with tab3:
    st.header("🔄 Crop Rotation Planner")
    st.markdown("Select your **current crop**. The system scores other crops based on NPK complementarity and climate compatibility to suggest the best rotation sequence.")

    if profiles.empty:
        st.error("Crop_recommendation.csv not loaded.")
    else:
        current_crop = st.selectbox("Current Crop:", sorted(profiles['label'].unique()), key="rot_crop")
        cur = profiles[profiles['label'] == current_crop].iloc[0]
        others = profiles[profiles['label'] != current_crop].copy()

        npk_diff  = ((others['N']-cur['N'])**2 + (others['P']-cur['P'])**2 + (others['K']-cur['K'])**2)**0.5
        clim_diff = ((others['temperature']-cur['temperature'])**2 + (others['humidity']-cur['humidity'])**2)**0.5
        others['score'] = (npk_diff / npk_diff.max()) * 0.65 - (clim_diff / clim_diff.max()) * 0.35
        top5 = others.nlargest(5, 'score')

        rc1, rc2 = st.columns([1, 2])
        with rc1:
            st.subheader(f"Top 5 Rotation Crops")
            for rank, (_, r) in enumerate(top5.iterrows(), 1):
                st.markdown(f"**{rank}. {r['label'].title()}** — score `{r['score']:.2f}`")

        with rc2:
            show = pd.concat([profiles[profiles['label'] == current_crop], top5]).copy()
            melt = show.melt(id_vars='label', value_vars=['N','P','K'], var_name='Nutrient', value_name='Value')
            melt['label'] = melt['label'].str.title()
            fig_rot = px.bar(melt, x='label', y='Value', color='Nutrient', barmode='group',
                             title="NPK Profile: Current Crop vs Rotation Candidates",
                             color_discrete_sequence=['#4ade80','#60a5fa','#f97316'])
            fig_rot.update_layout(height=360, xaxis_title="Crop", yaxis_title="mg/kg")
            st.plotly_chart(fig_rot, use_container_width=True)

        st.subheader("🌱 Soil Recovery Insights")
        if cur['N'] > profiles['N'].median():
            st.warning("🟢 High Nitrogen consumer — follow with a **legume** (e.g., chickpea, lentil) to fix nitrogen back into soil.")
        if cur['P'] > profiles['P'].median():
            st.info("🔵 High Phosphorous consumer — next crop should have **lower P requirements**.")
        if cur['K'] > profiles['K'].median():
            st.info("🟠 High Potassium consumer — rotate with a **shallow-rooted crop** to allow K recovery.")
        if cur['N'] <= profiles['N'].median() and cur['P'] <= profiles['P'].median() and cur['K'] <= profiles['K'].median():
            st.success("✅ Moderate nutrient consumer — most rotation options are safe for soil health.")

# ── TAB 4: REGION CLUSTERING ─────────────────────────────────────────────────
with tab4:
    st.header("🔵 Region Clustering — Agriculturally Similar Crops")
    st.markdown("**K-Means clustering** groups crops by soil and climate fingerprint, identifying which crops thrive under similar conditions — a core data mining technique.")

    k = st.slider("Number of Clusters (k):", 2, 6, 4)
    cdata, clust_cols = run_kmeans(df, k)

    fig_cl = px.scatter(cdata, x='PC1', y='PC2', color='Cluster', text='crop',
                        title="Crop Clusters by Soil & Climate Profile (PCA Projection)",
                        color_discrete_sequence=px.colors.qualitative.Safe)
    fig_cl.update_traces(textposition='top center', marker=dict(size=12))
    fig_cl.update_layout(height=500, xaxis_title="PC 1", yaxis_title="PC 2")
    st.plotly_chart(fig_cl, use_container_width=True)

    st.subheader("📋 Cluster Members")
    ccols = st.columns(k)
    for i, c in enumerate([f"Cluster {x+1}" for x in range(k)]):
        members = cdata[cdata['Cluster'] == c]['crop'].tolist()
        with ccols[i]:
            st.markdown(f"**{c}** ({len(members)} crops)")
            for m in members:
                st.markdown(f"- {m.title()}")

    st.subheader("📊 Cluster Centroids (Average Feature Values)")
    centroid = cdata.groupby('Cluster')[clust_cols].mean().round(2)
    st.dataframe(centroid, use_container_width=True)

# ── TAB 5: YIELD & PRODUCTION ─────────────────────────────────────────────────
with tab5:
    st.header("📈 Yield & Production Analysis")
    st.markdown("Historical yield data across **30 Indian states** from **1997–2020**, showing trends in crop productivity.")

    if yield_df.empty:
        st.error("crop_yield.csv not found.")
    else:
        all_yield_crops = sorted(yield_df['Crop'].dropna().unique())
        all_states      = sorted(yield_df['State'].dropna().unique())

        y1, y2 = st.columns(2)
        sel_ycrop = y1.multiselect("Select Crop(s):", all_yield_crops, default=['Rice','Wheat','Maize'])
        sel_state = y2.selectbox("Select State:", ["All States"] + all_states)

        yf = yield_df[yield_df['Crop'].isin(sel_ycrop)]
        if sel_state != "All States":
            yf = yf[yf['State'] == sel_state]

        # Yield trend over years
        trend = yf.groupby(['Crop_Year','Crop'])['Yield'].mean().reset_index()
        fig_trend = px.line(trend, x='Crop_Year', y='Yield', color='Crop',
                            title=f"Yield Trend Over Years ({sel_state})",
                            markers=True)
        fig_trend.update_layout(height=400, xaxis_title="Year", yaxis_title="Yield (kg/ha)")
        st.plotly_chart(fig_trend, use_container_width=True)

        # State-wise average yield (bar)
        st.subheader("State-wise Average Yield")
        state_avg = yield_df[yield_df['Crop'].isin(sel_ycrop)].groupby('State')['Yield'].mean().reset_index()
        state_avg = state_avg.sort_values('Yield', ascending=False)
        fig_state = px.bar(state_avg, x='State', y='Yield', color='Yield',
                           color_continuous_scale='Greens',
                           title="Average Yield by State (Selected Crops)")
        fig_state.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig_state, use_container_width=True)

        # Fertilizer vs Yield correlation
        st.subheader("🔗 Fertilizer Use vs Yield — Correlation")
        corr_df = yield_df[yield_df['Crop'].isin(sel_ycrop)].dropna(subset=['Fertilizer','Yield'])
        fig_corr = px.scatter(corr_df, x='Fertilizer', y='Yield', color='Crop',
                              trendline='ols', title="Fertilizer Use vs Crop Yield",
                              opacity=0.6)
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

# ── TAB 6: CROP REQUIREMENTS ─────────────────────────────────────────────────
with tab6:
    st.header("🌱 Crop Requirements — Soil & Climate")
    st.markdown("Reference guide showing the **ideal soil nutrients and climate conditions** for each crop based on aggregated research data.")

    npk_cols = [c for c in ['N_mean','P_mean','K_mean'] if c in df.columns]
    if npk_cols:
        st.subheader("NPK Requirements Heatmap")
        npk_df = df[['crop'] + npk_cols].dropna().set_index('crop')
        fig_h = px.imshow(npk_df, text_auto=".1f", color_continuous_scale="YlGnBu", aspect="auto",
                          title="N, P, K Requirements per Crop")
        fig_h.update_layout(height=580)
        st.plotly_chart(fig_h, use_container_width=True)

    st.subheader("Climate Requirements per Crop")
    clim_cols = [c for c in ['temperature','humidity','rainfall'] if c in df.columns]
    if clim_cols:
        sel_clim = st.selectbox("Select Parameter:", clim_cols,
                                format_func=lambda x: x.replace('_',' ').title())
        fig_clim = px.bar(df[['crop', sel_clim]].dropna().sort_values(sel_clim, ascending=False),
                          x='crop', y=sel_clim, color=sel_clim,
                          color_continuous_scale='Blues',
                          title=f"{sel_clim.title()} Requirements per Crop")
        fig_clim.update_layout(height=400, xaxis_tickangle=-30)
        st.plotly_chart(fig_clim, use_container_width=True)

    st.subheader("Detailed Crop Profile")
    sel_detail = st.selectbox("Select a Crop for Full Profile:", sorted(df['crop'].dropna().unique()), key="detail_crop")
    d_row = df[df['crop'] == sel_detail].iloc[0]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Nitrogen (N)",     f"{d_row.get('N_mean',0):.1f} mg/kg")
    d2.metric("Phosphorous (P)",  f"{d_row.get('P_mean',0):.1f} mg/kg")
    d3.metric("Potassium (K)",    f"{d_row.get('K_mean',0):.1f} mg/kg")
    d4.metric("pH",               f"{d_row.get('ph',0):.2f}")
    d5, d6, d7, d8 = st.columns(4)
    d5.metric("Temperature",  f"{d_row.get('temperature',0):.1f} °C")
    d6.metric("Humidity",     f"{d_row.get('humidity',0):.1f} %")
    d7.metric("Rainfall",     f"{d_row.get('rainfall',0):.1f} mm")
    d8.metric("Avg Yield",    f"{d_row.get('avg_yield',0):.1f} kg/ha")

# ── TAB 7: DISTRICT SOIL MAP ─────────────────────────────────────────────────
with tab7:
    st.header("🗺️ District-Level Soil Micronutrients")
    st.markdown("Explore **micronutrient availability** across Indian districts — crucial for region-specific crop planning.")

    if soil_df.empty:
        st.error("soil_district_df.csv not found.")
    else:
        st.write(f"Dataset covers **{soil_df.shape[0]} districts** across India.")
        micros = [c for c in soil_df.columns if c != 'District']
        snut = st.selectbox("Select Micronutrient:", micros)
        sorted_soil = soil_df[['District', snut]].dropna().sort_values(snut, ascending=False)

        sc1, sc2 = st.columns(2)
        with sc1:
            st.subheader(f"Top 20 Districts — {snut}")
            fig_t = px.bar(sorted_soil.head(20), x='District', y=snut,
                           color=snut, color_continuous_scale='Greens')
            fig_t.update_layout(xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig_t, use_container_width=True)
        with sc2:
            st.subheader(f"Bottom 20 Districts — {snut}")
            fig_b = px.bar(sorted_soil.tail(20).sort_values(snut), x='District', y=snut,
                           color=snut, color_continuous_scale='Reds_r')
            fig_b.update_layout(xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig_b, use_container_width=True)

        st.subheader("Distribution of Micronutrient Levels")
        fig_dist = px.histogram(sorted_soil, x=snut, nbins=30, title=f"Distribution of {snut} Across Districts",
                                color_discrete_sequence=['#4ade80'])
        fig_dist.update_layout(height=320)
        st.plotly_chart(fig_dist, use_container_width=True)