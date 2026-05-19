# Smart Crop Recommendation System — Dashboard Tabs Reference
**NIE Mysore | Data Mining Course Project**
Team: Parinitha BS · Prerika P · Snehil Singh Rokey · Satvik Singh

This document describes **every tab** in the Streamlit dashboard in full detail — the dataset used, the algorithm applied, why it was chosen, what it does, and how it works end-to-end.

---

## Tab 1 — 🌾 Crop Recommender

### What It Does
Takes user-supplied soil and climate values and predicts the **top 3 most suitable crops** using a trained machine learning classifier. Also shows how the user's conditions compare to the ideal profile for the best crop.

---

### Real-World Application

This tab mirrors systems already deployed in precision agriculture:
- **Government Soil Health Cards (India):** The PM Soil Health Card scheme provides NPK readings per plot — farmers can directly plug these values into the recommender to get a crop suggestion without consulting an agronomist.
- **IoT-based Smart Farming:** Sensor nodes (e.g., ESP32 + NPK sensor + DHT22) measure real-time soil and climate data. The Random Forest model can be deployed at the edge or via an API to give instant crop recommendations on the field.
- **Agri-fintech Credit Scoring:** Banks (e.g., NABARD, Kisan Credit Card) use crop suitability data to assess agricultural loan risk — lending more confidently to farmers who choose a crop that matches their land profile.
- **Seed Company Advisory:** Companies like Mahyco and Bayer use ML classifiers to recommend the right seed variety (a more fine-grained version of crop recommendation) to dealers in each district.

---

### Dataset Used — `Crop_recommendation.csv`
| Property | Detail |
|---|---|
| Location | `content/agri_data/Crop_recommendation.csv` |
| Rows | 2,200 samples |
| Crops Covered | 22 crop types |
| Features | N, P, K, temperature, humidity, ph, rainfall |
| Target | `label` (crop name) |

Each row represents a combination of soil + climate conditions under which a specific crop grows well. The dataset was collected from agricultural research and Kaggle.

---

### Algorithm — Random Forest Classifier

**What is Random Forest?**
An ensemble learning method that builds multiple decision trees during training and merges their results. Each tree votes on the output; the majority class wins.

**Why Random Forest for this tab?**
- Handles non-linear relationships between soil/climate features and crop type well
- Robust to outliers and noisy readings (soil sensor data can be noisy)
- Gives `predict_proba()` — probability scores per class, which powers the **confidence % display**
- Feature importance is built-in, enabling the importance chart
- Works well with 2,200 samples (not too large, not too small)

**How it's trained (in code):**
```python
feats = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
le = LabelEncoder()           # converts crop names → integers
y = le.fit_transform(rec_df['label'])
clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
clf.fit(rec_df[feats], y)
```

- `n_estimators=150` — 150 decision trees are built and averaged
- `random_state=42` — ensures reproducibility
- `n_jobs=-1` — uses all CPU cores for parallel training
- `LabelEncoder` maps crop names (strings) to integers for sklearn, then reverses them for display

**How prediction works:**
```python
inp   = np.array([[n_v, p_v, k_v, temp_v, hum_v, ph_v, rain_v]])
probs = model.predict_proba(inp)[0]   # probability for all 22 classes
top3  = sorted(enumerate(probs), key=lambda x: -x[1])[:3]
top3  = [(le.classes_[i], p * 100) for i, p in top3]
```

The 7 input values are passed as a single-row array. `predict_proba` returns the probability of each of the 22 crops. The top 3 by probability are shown as 🥇🥈🥉 with their confidence %.

---

### Visualizations in This Tab

#### 1. Input Sliders (Soil + Climate)
| Parameter | Range | Default |
|---|---|---|
| Nitrogen (N) | 0–150 mg/kg | 60 |
| Phosphorous (P) | 0–150 mg/kg | 60 |
| Potassium (K) | 0–210 mg/kg | 40 |
| pH Level | 3.0–10.0 | 6.5 |
| Temperature | 5–50 °C | 25.0 |
| Humidity | 10–100 % | 70.0 |
| Rainfall | 20–300 mm | 100.0 |

These defaults are set near typical Indian agricultural averages.

#### 2. Top 3 Predicted Crops (Metric Cards)
Shows 🥇🥈🥉 crops with exact confidence %. If the top crop is near 100%, conditions are clearly optimal. If 3 crops are close (e.g. 35/33/32%), the soil is in a borderline zone.

#### 3. Radar Chart — Your Input vs Ideal Profile
**What:** A polar/spider chart with 7 axes (N, P, K, Temp, Humidity, pH, Rainfall). Two traces are overlaid:
- 🟢 Green = User's current input values (normalized 0–1)
- 🔵 Blue = Ideal median profile for the top predicted crop

**Why:** Instantly shows which parameters are deficient or excessive compared to what the recommended crop actually needs. More intuitive than a table of numbers.

**How normalization works:**
```python
maxv = [150, 150, 210, 50, 100, 10, 300]   # max of each axis
u_vals = [n_v/maxv[0], p_v/maxv[1], ...]   # user values → 0–1
i_vals = [ideal['N']/maxv[0], ...]          # ideal medians → 0–1
```

The `profiles` DataFrame is computed once via `rec_df.groupby('label')[...].median()` — giving the median soil/climate conditions per crop across all 2,200 rows.

#### 4. Feature Importance Bar Chart (Horizontal)
**What:** Horizontal bar chart showing how much each of the 7 features contributed to the Random Forest's decisions.

**How it's derived:**
```python
imp_df = pd.DataFrame({
    'Feature': feat_cols,
    'Importance': model.feature_importances_
})
```

`feature_importances_` in sklearn RF = mean decrease in Gini impurity across all 150 trees for each feature. Higher = more influential in splitting decisions.

**Typical finding:** Rainfall and humidity tend to dominate, reflecting India's monsoon-driven agriculture.

---

## Tab 2 — 🧪 Fertilizer Advisor

### What It Does
Given a selected crop, shows the **recommended fertilizer, soil type, and moisture**. Then performs a **nutrient gap analysis** — the user enters current soil levels, and the dashboard computes what's deficient or excessive.

---

### Real-World Application

Nutrient gap analysis is a cornerstone of modern precision agriculture:
- **Variable Rate Technology (VRT):** Tractors equipped with GPS and VRT applicators vary fertilizer dosage field-by-field based on gap analysis output — applying more where deficient, less where excessive. This reduces input cost by 15–30%.
- **Soil Health Card Recommendations:** The Indian government's soil health card portal uses exactly this logic — measuring current NPK, comparing to crop requirements, and printing deficiency warnings for the farmer.
- **Reducing Fertilizer Overuse:** Over-application of Nitrogen causes groundwater nitrate contamination (a major issue in Punjab). Gap analysis prevents excess by flagging over-application before it happens.
- **Cooperative Farming Advisory:** FPOs (Farmer Producer Organisations) use bulk soil test data and gap analysis to make collective purchasing decisions for fertilizers, reducing procurement costs.

---

### Dataset Used — `master_crop_df.csv`
| Property | Detail |
|---|---|
| Location | `content/agri_data/master_crop_df.csv` |
| Rows | 22 crops (one row per crop — aggregated) |
| Key Columns Used | `fertilizer_name`, `soil_type`, `fert_moisture`, `fert_nitrogen`, `fert_phosphorous`, `fert_potassium`, `N_mean`, `P_mean`, `K_mean` |

This is a custom-aggregated reference table. Each row is one crop with its known agronomic requirements synthesized from research data.

---

### Algorithm — Rule-Based Gap Analysis (No ML Here)

**Why no ML in this tab?**
Fertilizer recommendations are domain-knowledge-based. The NPK requirements for crops are well-established in agricultural science. A rules engine is more explainable and trustworthy than a black-box model for prescriptive advice.

**Gap Analysis Logic:**
```python
gap = ideal_value - current_soil_value
if gap > 5:   → DEFICIENT → recommend more fertilizer
if gap < -5:  → EXCESS    → recommend reducing application
else:         → OPTIMAL
```

The ±5 mg/kg tolerance prevents over-alerting for minor deviations.

---

### Visualizations in This Tab

#### 1. Three Metric Cards (Fertilizer, Soil Type, Moisture)
Quick reference pulled directly from `master_crop_df.csv` for the selected crop.

#### 2. Required NPK Bar Chart
Shows the absolute NPK values required in the fertilizer for the selected crop (`fert_nitrogen`, `fert_phosphorous`, `fert_potassium`). Color-coded: 🟢N, 🔵P, 🟠K.

#### 3. Soil Nutrient Gap Analysis — Grouped Bar Chart
The user inputs their **current** N, P, K levels. The chart shows Current vs Ideal side-by-side for each nutrient.

- Default inputs are pre-filled at 80% of the ideal value to simulate a typical deficient soil scenario
- The ideal values come from `N_mean`, `P_mean`, `K_mean` in `master_crop_df.csv`

#### 4. Recommendations (Warning/Info/Success Alerts)
One alert per nutrient, dynamically generated based on gap analysis. Uses Streamlit's `st.warning`, `st.info`, `st.success` for visual differentiation.

---

## Tab 3 — 🔄 Crop Rotation Planner

### What It Does
The user selects their **current crop**. The system scores all other crops on how complementary they are in terms of NPK usage, and recommends the top 5 rotation candidates.

---

### Real-World Application

Crop rotation planning has direct, high-impact agricultural applications:
- **Soil Fertility Management:** Rotating a high-Nitrogen consumer (rice) with a Nitrogen-fixing legume (chickpea, lentil) naturally replenishes soil N — reducing synthetic urea use by up to 25 kg/ha in the following season, documented by ICAR studies.
- **Pest and Disease Cycle Breaking:** Rotating crops disrupts host-specific pest cycles. Alternating rice with pulses is a recommended integrated pest management (IPM) strategy across South and Southeast Asia.
- **MGNREGS and Govt. Scheme Planning:** State agriculture departments use rotation plans to advise farmers on subsidy-eligible crops (e.g., pulses under National Food Security Mission) while keeping soil health intact.
- **Carbon Credit Farming:** Sustainable rotation plans (especially those incorporating legumes) qualify farms for carbon credit programs, enabling farmers to sell credits on voluntary carbon markets.
- **Export Crop Planning:** For agri-exporters supplying regulated markets (EU, USA), crop rotation records demonstrating soil stewardship are required for GlobalGAP certification.

---

### Dataset Used — `Crop_recommendation.csv` (via `profiles` DataFrame)
The `profiles` table is the per-crop **median** of all 7 soil+climate features, computed once:
```python
profiles = rec_df.groupby('label')[['N','P','K','temperature','humidity','ph','rainfall']].median()
```

This gives one "fingerprint" row per crop — its typical growing conditions.

---

### Algorithm — NPK Complementarity Scoring

**Concept:** After harvesting a high-N crop (e.g., rice), the soil is depleted in N. The next crop should ideally require different (especially lower) N levels to allow soil recovery, while being compatible in temperature and humidity (since the farm's climate doesn't change).

**Scoring Formula:**
```python
npk_diff  = sqrt((N2-N1)² + (P2-P1)² + (K2-K1)²)  # Euclidean NPK distance
clim_diff = sqrt((temp2-temp1)² + (hum2-hum1)²)    # Climate distance

score = (npk_diff / npk_diff.max()) * 0.65
      - (clim_diff / clim_diff.max()) * 0.35
```

**Why this formula?**
- **High NPK distance = good** → the next crop uses different nutrients, reducing depletion of any single nutrient
- **Low climate distance = good** → the next crop can actually grow in the same region's climate
- Weight: 65% NPK complementarity, 35% climate penalty — prioritizes nutrient recovery while ensuring feasibility

**Why not ML here?**
Crop rotation is an optimization problem with agronomic domain rules. The scoring function encodes exactly what agronomists recommend: diversify nutrient consumption while staying climate-compatible. ML would need labels (rotation outcome data) which doesn't exist at scale.

---

### Visualizations in This Tab

#### 1. Top 5 Ranked Rotation Crops (Text List)
Crops sorted by score descending. Score shown to 2 decimal places.

#### 2. NPK Profile Grouped Bar Chart
Current crop + top 5 rotation candidates shown side-by-side. Lets the user visually confirm the NPK diversity. Uses `profiles.melt()` to reshape wide → long for Plotly.

#### 3. Soil Recovery Insights (Dynamic Alerts)
Rule-based advice based on where the current crop sits relative to the median:
- **High N consumer** → follow with a legume (nitrogen-fixing)
- **High P consumer** → next crop should have lower P demand
- **High K consumer** → rotate with shallow-rooted crops
- **Moderate on all** → most rotations are safe

---

## Tab 4 — 🔵 Region Clustering

### What It Does
Groups all 22 crops into **k clusters** based on their soil and climate fingerprint. Crops in the same cluster thrive under similar agricultural conditions — meaning a region suited for one crop in a cluster is likely suited for others in the same cluster.

---

### Real-World Application

Unsupervised crop clustering has broad applications in agricultural policy and planning:
- **Agro-Ecological Zone (AEZ) Mapping:** ICAR and FAO use clustering (including K-Means) to delineate agro-ecological zones across India — regions with similar soil-climate profiles get the same advisory package, crop insurance premium, and MSP support price.
- **Crop Diversification Policy:** If a state grows only Rice (high-water crop), the clustering tab reveals which crops in the same cluster could substitute — used by the PM-KISAN scheme to promote diversification away from water-intensive crops in Punjab and Haryana.
- **Insurance Risk Pooling:** Crop insurance providers (PMFBY) cluster districts by crop-climate profile to pool actuarial risk — districts in the same cluster share similar yield volatility, enabling more accurate premium setting.
- **Agri-Startup Market Segmentation:** Companies like DeHaat and AgroStar use clustering to segment their farmer customer base — serving each cluster with tailored product recommendations (seeds, inputs, equipment).
- **Climate Resilience Planning:** As climate shifts, clusters will reorganize — crops currently in a "tropical-humid" cluster may shift toward a "semi-arid" cluster. Tracking this over time is a climate adaptation planning tool.

---

### Dataset Used — `master_crop_df.csv`
Uses these columns: `N_mean`, `P_mean`, `K_mean`, `temperature`, `humidity`, `ph`, `rainfall`.
Rows with any missing value in these columns are dropped before clustering.

---

### Algorithm 1 — K-Means Clustering

**What is K-Means?**
An unsupervised algorithm that partitions n data points into k clusters by minimizing within-cluster variance (sum of squared distances to the centroid).

**Why K-Means?**
- Dataset is small (22 crops) → K-Means converges fast and is interpretable
- No labels available → unsupervised method is appropriate
- Goal is pattern discovery (which crops share conditions), not prediction

**How it runs:**
```python
cols = ['N_mean','P_mean','K_mean','temperature','humidity','ph','rainfall']
Xs   = StandardScaler().fit_transform(data[cols])   # normalize
data['Cluster'] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
```

- **StandardScaler is critical** — NPK values are in mg/kg (0–150), temperature in °C (5–50), rainfall in mm (20–300). Without scaling, rainfall would dominate the distance metric purely due to its larger numeric range.
- `n_init=10` — K-Means runs 10 times with different random seeds and picks the best result (lowest inertia), reducing the chance of a bad local minimum.
- k is user-controlled via a slider (2–6), allowing exploration of granularity.

---

### Algorithm 2 — PCA (Principal Component Analysis)

**What is PCA?**
A dimensionality reduction technique that projects high-dimensional data onto its axes of maximum variance (principal components). Here it compresses 7 features → 2 components for 2D plotting.

**Why PCA?**
- 7-dimensional cluster data cannot be visualized directly
- PCA preserves the maximum variance in 2D, giving the most faithful 2D representation of cluster separation
- The scatter plot positions reflect actual feature-space distances

**How it runs:**
```python
pc = PCA(n_components=2).fit_transform(Xs)
data['PC1'], data['PC2'] = pc[:, 0], pc[:, 1]
```

Applied on the **same scaled data** used for clustering, so the 2D positions are consistent with the cluster assignments.

---

### Visualizations in This Tab

#### 1. PCA Scatter Plot (Cluster Map)
Each dot = one crop. Color = cluster. Crop name shown as text label. Axes = PC1 and PC2 (abstract dimensions, not raw features). Crops close together have similar soil+climate needs.

#### 2. Cluster Members List
For each cluster, shows all crop members. Helps interpret what the cluster represents (e.g., "tropical high-humidity crops" or "dry arid crops").

#### 3. Cluster Centroids Table
Average feature values per cluster. This is the interpretable "profile" of each cluster. Lets you say: "Cluster 3 crops need high N (~90), low rainfall (~60mm), and moderate temperature."

---

## Tab 5 — 📈 Yield & Production Analysis

### What It Does
Explores **historical crop yield data** across Indian states from 1997–2020. Shows yield trends over time, state-level comparisons, and the correlation between fertilizer use and yield.

---

### Real-World Application

Yield and production trend analysis is directly used across the agricultural value chain:
- **Minimum Support Price (MSP) Fixation:** The Commission for Agricultural Costs and Prices (CACP) analyzes multi-year yield trends (exactly like this tab) to set the annual MSP, ensuring farmers cover their cost of production.
- **Food Security Forecasting:** FCI (Food Corporation of India) and state governments use historical yield-by-state data to plan buffer stock procurement and Public Distribution System (PDS) allocations.
- **Fertilizer Industry Planning:** Companies like Coromandel and NFL use state-wise fertilizer–yield correlation (OLS trendline) to forecast demand and plan production schedules.
- **Agricultural Loan NPA Prediction:** RBI and NABARD analyze yield trends in states where banks have high agricultural loan exposure — a declining multi-year yield trend is a leading indicator of future NPAs (Non-Performing Assets).
- **Commodity Trading (Futures Market):** NCDEX and MCX traders use yield trend analysis to anticipate crop supply and take positions on commodity futures — a falling yield trend in a key producing state moves commodity prices.
- **Climate Impact Research:** Researchers correlate yield trend dips with ENSO (El Niño) events, validating that rainfall deficits in specific years caused the observed yield drop — directly actionable for climate-smart agriculture.

---

### Dataset Used — `crop_yield.csv`
| Property | Detail |
|---|---|
| Location | `content/agri_data/crop_yield.csv` |
| Rows | ~246,000 records |
| Key Columns | `Crop`, `State`, `Crop_Year`, `Yield` (kg/ha), `Fertilizer` (kg/ha) |
| Coverage | 30 Indian states, 1997–2020, multiple crops |

This is the largest dataset in the project (~1.6 MB). It comes from the Indian Ministry of Agriculture via Kaggle.

---

### Algorithms & Techniques Used

#### 1. Group-By Aggregation (Yield Trend)
```python
trend = yf.groupby(['Crop_Year','Crop'])['Yield'].mean().reset_index()
```
Averages yield per year per crop. Used for the trend line chart. Pure pandas aggregation — no ML needed for time-series exploration.

#### 2. OLS Trendline (Fertilizer vs Yield)
```python
fig_corr = px.scatter(..., trendline='ols', ...)
```
Plotly uses `statsmodels` under the hood to fit an **Ordinary Least Squares** regression line on the scatter plot.

**What OLS does:** Fits the line `Yield = α + β × Fertilizer` that minimizes the sum of squared residuals.

**Why OLS here?**
- Simple linear regression makes the relationship between fertilizer use and yield visually interpretable
- The slope β directly answers: "For every additional kg/ha of fertilizer, how much does yield increase?"
- OLS is the standard first-pass for correlation analysis in economics and agriculture

**Why this matters for the project:** Demonstrates a key data mining insight — whether more fertilizer actually improves yield or shows diminishing returns (non-linearity would show up as the scatter diverging from the trendline).

---

### Visualizations in This Tab

#### 1. Yield Trend Line Chart (Multi-Crop, Multi-Year)
User selects one or more crops and a state. The chart shows average yield per year as connected lines. Markers on each year make it easier to spot anomalies or dips (drought years).

#### 2. State-Wise Average Yield Bar Chart
Horizontal scroll bar chart showing all states ranked by average yield for the selected crops. Color gradient (Greens) encodes the yield magnitude. Quickly shows which states are the highest producers.

#### 3. Fertilizer vs Yield Scatter + OLS Trendline
One dot per observation (state × year × crop). X-axis = fertilizer applied, Y-axis = yield. OLS line overlaid per crop. Reveals whether fertilizer use is positively correlated, uncorrelated, or shows diminishing returns.

---

## Tab 6 — 🌱 Crop Requirements

### What It Does
A **reference guide** showing the ideal soil and climate conditions for every crop. No prediction — this is a data exploration and lookup tab.

---

### Real-World Application

Crop requirement reference data is fundamental to agricultural extension and advisory services:
- **Kisan Call Centre (KCC) Advisory:** Government-run helplines (1800-180-1551) use exactly this kind of reference table to answer farmer queries — "What NPK should I apply for paddy?" is answered from a requirements lookup, not a model.
- **Field Extension Officers:** ATMA (Agriculture Technology Management Agency) officers carry printed crop requirement cards on field visits. A digital version (this tab) reduces errors and keeps data up-to-date.
- **Precision Irrigation Scheduling:** Knowing the humidity and rainfall requirements per crop enables drip/sprinkler irrigation controllers to schedule watering. Low-humidity crops (chickpea: 16%) need very different scheduling than high-humidity crops (coconut: 94%).
- **Greenhouse Climate Control:** Polyhouse farmers set temperature and humidity targets based on the crop requirement profile. This tab serves as a quick lookup before programming the climate control unit.
- **Curriculum and Training:** Agricultural universities (UAS Bangalore, IARI Delhi) use requirement profiles in classroom teaching. This heatmap view helps students instantly compare crops — a pedagogical tool.
- **Input Retailer Recommendations:** Agrochemical retailers (who often serve as de facto advisors) use NPK requirement tables to recommend the right fertilizer grade (e.g., DAP for P-heavy crops, MOP for K-heavy crops).

---

### Dataset Used — `master_crop_df.csv`
Uses all agronomic columns: `N_mean`, `P_mean`, `K_mean`, `temperature`, `humidity`, `rainfall`, `ph`, `avg_yield`.

---

### Visualizations in This Tab

#### 1. NPK Heatmap (All Crops × N/P/K)
```python
fig_h = px.imshow(npk_df, text_auto=".1f", color_continuous_scale="YlGnBu")
```
A matrix heatmap where rows = crops, columns = N/P/K. Cell color encodes the value; numbers are printed inside. Allows instant comparison: which crops are heavy N feeders? Which are K-light?

**Why a heatmap?** It's the most compact way to compare 22 crops × 3 nutrients simultaneously. Color makes outliers immediately visible.

#### 2. Climate Requirements Bar Chart (Interactive)
Dropdown selects temperature, humidity, or rainfall. A sorted bar chart shows all crops ranked by that parameter. Color gradient encodes the value.

**Purpose:** Helps a farmer in a specific climate zone (e.g., low rainfall region) see which crops have the lowest rainfall requirements at a glance.

#### 3. Detailed Crop Profile (8 Metric Cards)
Selecting a crop shows a full profile: N, P, K, pH, Temperature, Humidity, Rainfall, Avg Yield — each in a separate metric card. A quick one-crop lookup for field use.

---

## Tab 7 — 🗺️ District Soil Map

### What It Does
Explores **micronutrient levels** (e.g., Zinc, Boron, Manganese) across Indian districts. Helps identify which districts are deficient in specific micronutrients, enabling region-specific fertilization advice.

---

### Real-World Application

District-level micronutrient mapping has significant public health and agricultural policy implications:
- **Soil Health Card Scheme Targeting:** The Government of India's SHC scheme prioritizes districts with high micronutrient deficiency for subsidized soil testing and micronutrient kits. This tab replicates the prioritization logic used by state agriculture departments.
- **Hidden Hunger / Biofortification:** Zinc deficiency in soil leads to Zinc deficiency in crops, which directly causes stunting and immune deficiency in populations consuming those crops. Districts in the bottom-20 Zinc band are priority zones for Zinc-biofortified crop varieties (e.g., CIMMYT's Zinc wheat).
- **Micronutrient Fertilizer Distribution:** Companies like Bharat Fertilisers and Indian Potash Limited use district-level deficiency maps to deploy micronutrient blends (ZnSO₄, borax) to the right markets — avoiding wastage in already-sufficient districts.
- **ICAR Research Station Placement:** Research stations conducting soil restoration trials are located in districts identified as chronically deficient. This tab can guide where to establish new demonstration plots.
- **Water Quality Monitoring:** High Boron or Manganese in soil often correlates with industrial effluent contamination. Districts in the top-20 for these nutrients may warrant groundwater quality investigation alongside agricultural intervention.
- **State Budget Allocation:** Agriculture secretaries use micronutrient distribution data (histogram) to estimate what fraction of the state's districts need intervention — directly informing subsidy budget allocation for the upcoming fiscal year.

---

### Dataset Used — `soil_district_df.csv`
| Property | Detail |
|---|---|
| Location | `content/agri_data/soil_district_df.csv` |
| Key Columns | `District`, + one column per micronutrient |
| Coverage | Multiple Indian districts |

This dataset was sourced from soil health card survey data (Government of India initiative).

---

### Algorithm — Descriptive Statistics + Ranking

No predictive algorithm is used here — this is a **data exploration** tab. Operations performed:
- **Sort descending/ascending** to get top-20 and bottom-20 districts by micronutrient level
- **Histogram binning** (30 bins) to show the distribution of a nutrient across all districts

**Why descriptive stats here?**
Micronutrient data is ground-truth measured values. The insight is the distribution itself — how widespread is Zinc deficiency? Are most districts clustered around a mean, or is there high variance? These questions are answered by ranking and histograms, not prediction.

---

### Visualizations in This Tab

#### 1. Top 20 Districts Bar Chart (Highest Micronutrient)
Districts with the highest levels of the selected micronutrient. Color-coded green (Greens scale). These districts may be over-supplemented or naturally rich in that nutrient.

#### 2. Bottom 20 Districts Bar Chart (Lowest Micronutrient)
Districts with the lowest levels. Color-coded red (Reds_r scale — darker = more deficient). These are the districts most in need of micronutrient supplementation.

#### 3. Distribution Histogram
A histogram with 30 bins showing how micronutrient levels are distributed across all districts. Reveals whether the distribution is normal, skewed, or bimodal. A left-skewed distribution means most districts are deficient with a few outliers that are rich.

---

## Summary Table — Algorithms Across All Tabs

| Tab | Algorithm / Technique | Type | Why Used |
|---|---|---|---|
| 🌾 Crop Recommender | Random Forest Classifier | Supervised ML | Multi-class prediction with confidence scores |
| 🌾 Crop Recommender | Label Encoding | Preprocessing | Convert crop names to integers for sklearn |
| 🌾 Crop Recommender | Radar Chart (Plotly) | Visualization | Multi-axis comparison of 7 parameters |
| 🧪 Fertilizer Advisor | Rule-Based Gap Analysis | Domain Logic | Prescriptive advice with agronomic thresholds |
| 🔄 Crop Rotation | NPK Complementarity Scoring | Custom Heuristic | Encodes agronomic rotation theory as a formula |
| 🔵 Region Clustering | K-Means Clustering | Unsupervised ML | Group crops by soil+climate similarity |
| 🔵 Region Clustering | StandardScaler | Preprocessing | Normalize features before distance-based clustering |
| 🔵 Region Clustering | PCA (2 components) | Dimensionality Reduction | Compress 7 features → 2D for visualization |
| 📈 Yield & Production | Group-By Aggregation | Descriptive Statistics | Trend analysis by year and state |
| 📈 Yield & Production | OLS Regression (trendline) | Statistical Model | Quantify fertilizer–yield relationship |
| 🌱 Crop Requirements | Heatmap (px.imshow) | Visualization | Compact multi-crop multi-nutrient comparison |
| 🗺️ District Soil Map | Ranking + Histogramming | Descriptive Statistics | Identify deficient/rich districts |

---

## Summary Table — Datasets Across All Tabs

| Dataset | Size | Used In |
|---|---|---|
| `master_crop_df.csv` | 22 rows | Tab 2 (Fertilizer), Tab 3 (Rotation via profiles), Tab 4 (Clustering), Tab 6 (Requirements) |
| `Crop_recommendation.csv` | 2,200 rows | Tab 1 (RF training), Tab 3 (Rotation profiles) |
| `crop_yield.csv` | ~246,000 rows | Tab 5 (Yield & Production) |
| `soil_district_df.csv` | District-level | Tab 7 (District Soil Map) |
| `Fertilizer Prediction.csv` | Small | Not directly used in current tabs |
| `soil.csv` | Medium | Not directly used in current tabs |
| `crop_production.csv` | Large | Not directly used in current tabs |

---

*Generated for NIE Mysore Data Mining Project — Smart Crop Recommendation System*
