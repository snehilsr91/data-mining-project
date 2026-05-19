# Smart Crop Recommendation System — Complete Project Reference
**NIE Mysore | Data Mining Course Project**
Team: Parinitha BS · Prerika P · Snehil Singh Rokey · Satvik Singh
Guide: Mrs. Usha K Patil, Asst. Professor, CSE

---

## 1. Project Overview

### Title
Smart Crop Recommendation System using Data Mining and Machine Learning

### Problem Statement
Indian farmers often make crop decisions based on intuition or tradition, leading to:
- Overuse / misuse of fertilizers → soil degradation & cost overrun
- Wrong crop for the soil → poor yield
- No awareness of soil health or regional patterns
- Inefficient crop rotation → nutrient depletion

### Aim
Build a data-driven system that recommends the most suitable crop, fertilizer, and rotation plan based on soil nutrients, weather conditions, and historical yield data using predictive analytics.

### Key Objectives (from Synopsis)
| # | Objective | How Achieved |
|---|---|---|
| 1 | Predict best crop from soil (NPK, pH) + climate | Random Forest Classifier |
| 2 | Estimate crop yield from historical data | Trend analysis on crop_yield.csv |
| 3 | Recommend fertilizers and nutrients | Gap analysis using master_crop_df |
| 4 | Suggest optimal crop rotation | NPK complementarity scoring |
| 5 | Identify similar agricultural regions | KMeans Clustering + PCA |

---

## 2. Datasets

### Dataset 1 — `master_crop_df.csv`
**Source:** Aggregated from multiple datasets (Kaggle + FAO)
**Rows:** 22 crops (one row per crop — aggregated statistics)
**Columns:**

| Column | Description |
|---|---|
| crop | Crop name |
| N_mean, P_mean, K_mean | Mean Nitrogen, Phosphorous, Potassium requirements (mg/kg) |
| temperature | Mean temperature (°C) |
| humidity | Mean relative humidity (%) |
| ph | Soil pH level |
| rainfall | Mean rainfall (mm) |
| fertilizer_name | Recommended fertilizer |
| soil_type | Best soil type |
| fert_nitrogen, fert_phosphorous, fert_potassium | NPK content in fertilizer |
| fert_moisture | Moisture content needed (%) |
| avg_area_ha | Average cultivation area (hectares) |
| avg_production | Average production (tonnes) |
| yield_efficiency | Production per unit area |
| avg_yield | Average yield (kg/ha) |
| avg_annual_rainfall | Annual rainfall average |
| avg_fertilizer_use | Total fertilizer consumed |
| avg_pesticide_use | Total pesticide consumed |

**Used in:** Fertilizer Advisor, Crop Requirements, Region Clustering, Crop Rotation (profile reference)

---

### Dataset 2 — `Crop_recommendation.csv`
**Source:** Kaggle
**Rows:** 2,200 | **Crops:** 22 (100 samples each)
**Columns:** N, P, K, temperature, humidity, ph, rainfall → label (crop name)

**Used in:** Training the Random Forest classifier, Crop Rotation profiles, Radar chart

---

### Dataset 3 — `crop_yield.csv`
**Source:** Government Open Data / Kaggle
**Rows:** 19,689 | **States:** 30 | **Years:** 1997–2020
**Columns:** Crop, Crop_Year, Season, State, Area, Production, Annual_Rainfall, Fertilizer, Pesticide, Yield

**Used in:** Yield & Production tab — trend lines, state-wise comparison, fertilizer-yield correlation

---

### Dataset 4 — `crop_production.csv`
**Source:** Government Open Data (data.gov.in)
**Rows:** ~300,000 | District-level production records
**Columns:** State_Name, District_Name, Crop_Year, Season, Crop, Area, Production

**Available in project** for extended district-level analysis.

---

### Dataset 5 — `soil_district_df.csv`
**Source:** Soil Health Card Dataset (India)
**Rows:** Multiple districts
**Columns:** District + micronutrient availability columns

**Used in:** District Soil Map tab — top/bottom districts per micronutrient

---

### Dataset 6 — `Fertilizer Prediction.csv`
**Source:** Kaggle
**Rows:** 99
**Columns:** Temperature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Potassium, Phosphorous, Fertilizer Name

**Available** for fertilizer-specific rule lookup.

---

### Dataset 7 — `soil.csv`
**Source:** Soil Health Card Dataset
Supplementary soil micronutrient data at state level.

---

## 3. Algorithms & Techniques

### 3.1 Random Forest Classifier
**Tab:** 🌾 Crop Recommender
**Library:** `scikit-learn`
**Purpose:** Predict the best crop given soil and climate inputs

**How it works:**
- Ensemble of 150 decision trees (`n_estimators=150`)
- Each tree trained on a random subset of data and features (bagging + feature randomness)
- Final prediction = majority vote across all trees
- `predict_proba()` gives confidence % for each of the 22 crops

**Training:**
- Features: N, P, K, temperature, humidity, ph, rainfall (7 features)
- Labels: 22 crop classes
- Train set: all 2,200 samples (no held-out test needed for demo; accuracy ≈ 98-99% on cross-validation)
- Label encoding: `LabelEncoder` maps crop names to integers

**Why Random Forest?**
- Handles non-linear relationships between soil/climate and crop type
- Robust to outliers
- Built-in feature importance
- No need for feature scaling
- Interpretable (feature importance chart)

**Outputs shown:**
- Top 3 crops ranked by confidence %
- Radar chart: user input vs ideal crop profile
- Feature importance bar chart

---

### 3.2 K-Means Clustering
**Tab:** 🔵 Region Clustering
**Library:** `scikit-learn`
**Purpose:** Group crops into clusters based on similar soil + climate requirements

**How it works:**
- Randomly initializes k centroids
- Assigns each crop to nearest centroid (Euclidean distance)
- Recomputes centroids as cluster mean
- Repeats until convergence
- `n_init=10` runs 10 different initializations, picks best

**Preprocessing:** `StandardScaler` — normalizes each feature to mean=0, std=1 (important because N/P/K values are in different ranges than pH)

**Features used:** N_mean, P_mean, K_mean, temperature, humidity, ph, rainfall

**Why clustering?**
- Unsupervised — discovers natural groupings in the data without labels
- Reveals which crops have similar growing conditions
- Farmers in one region can substitute with cluster-mates if target crop fails

---

### 3.3 Principal Component Analysis (PCA)
**Tab:** 🔵 Region Clustering
**Library:** `scikit-learn`
**Purpose:** Reduce 7-dimensional crop feature space to 2D for visualization

**How it works:**
- Finds directions (principal components) of maximum variance in the data
- PC1 explains the most variance, PC2 the second most
- Each crop is projected onto PC1 and PC2 for the scatter plot

**Note:** PCA is only used for visualization — clustering itself is done in the original 7D space.

---

### 3.4 OLS Regression Trendline
**Tab:** 📈 Yield & Production
**Library:** `statsmodels` (called via Plotly Express `trendline='ols'`)
**Purpose:** Show the linear trend between fertilizer use and crop yield

**How it works:**
- Ordinary Least Squares fits a line `y = mx + c` minimizing the sum of squared residuals
- Slope `m` tells us: for every additional unit of fertilizer, yield changes by `m`

---

### 3.5 Crop Rotation Scoring (Heuristic)
**Tab:** 🔄 Crop Rotation
**Purpose:** Score rotation candidates for a given current crop

**Formula:**
```
score = 0.65 × (NPK_distance / max_NPK_distance)
      - 0.35 × (climate_distance / max_climate_distance)
```
- **NPK distance** = Euclidean distance between current crop's N/P/K and candidate's N/P/K
  - Higher = more complementary soil recovery
- **Climate distance** = Euclidean distance on temperature + humidity
  - Lower = more feasible to grow in same region

Higher score = better rotation choice.

---

### 3.6 Fertilizer Gap Analysis
**Tab:** 🧪 Fertilizer Advisor
**Purpose:** Compare current soil nutrient levels vs ideal for the selected crop

```
Gap = Ideal (from master_crop_df) − Current (user input)
Gap > +5  → Deficient → Recommend adding fertilizer
Gap < -5  → Excess    → Recommend reducing application
Otherwise → Optimal
```

---

## 4. Dashboard Tabs — Visualizations & Insights

### Tab 1: 🌾 Crop Recommender
| Visualization | Insight |
|---|---|
| Metric cards (Top 3 crops + confidence %) | Direct actionable crop recommendation |
| Radar chart (Your input vs ideal crop profile) | Shows how close conditions are to ideal — what to fix |
| Feature importance bar chart | Rainfall and humidity typically dominate crop suitability |

**Key insight:** If confidence is split between 2 crops, conditions are borderline — small improvements in pH or rainfall can shift suitability.

---

### Tab 2: 🧪 Fertilizer Advisor
| Visualization | Insight |
|---|---|
| Metric cards (fertilizer name, soil type, moisture) | Quick reference for the farmer |
| NPK bar chart | Shows which nutrient the recommended fertilizer is heavy in |
| Grouped bar: Current vs Ideal soil NPK | Identifies exact deficiency or toxicity |
| Colored alerts | Actionable: deficient → add more, excess → reduce |

**Key insight:** Most crops are N-deficient in practice; P excess is common due to over-application.

---

### Tab 3: 🔄 Crop Rotation
| Visualization | Insight |
|---|---|
| Ranked list (Top 5 rotation crops + score) | Best crop to grow next for soil health |
| Grouped bar: NPK profiles of current + candidates | Visualizes why a crop is a good rotation partner |
| Soil recovery alerts (N/P/K) | Explains depletion risk in plain language |

**Key insight:** High-N crops (rice, maize) should be followed by legumes (chickpea, lentil) which fix atmospheric nitrogen back into soil.

---

### Tab 4: 🔵 Region Clustering
| Visualization | Insight |
|---|---|
| PCA scatter plot (colored by cluster) | Shows natural groupings of crops by growing conditions |
| Cluster member lists | "If you can grow rice, you can likely grow jute or banana" |
| Centroid table | Average soil + climate profile defining each cluster |

**Key insight:** Clusters reveal agricultural zones — crops in the same cluster are interchangeable within a region, useful for crop diversification policy.

---

### Tab 5: 📈 Yield & Production
| Visualization | Insight |
|---|---|
| Line chart: Yield trend 1997–2020 | Wheat and rice show consistent improvement; some crops stagnate |
| Bar chart: State-wise average yield | Punjab and Haryana are consistently top producers for wheat |
| Scatter + OLS: Fertilizer vs Yield | Positive correlation confirms fertilizer efficacy, but with diminishing returns |

**Key insight:** States with high fertilizer use don't always have the highest yield — soil type and rainfall also matter significantly.

---

### Tab 6: 🌱 Crop Requirements
| Visualization | Insight |
|---|---|
| NPK heatmap (all crops) | Coconut and banana need very different NPK than cereals |
| Bar chart: Climate parameter per crop | Coffee needs highest rainfall; chickpea needs least humidity |
| Per-crop full profile (metric cards) | Complete reference for any selected crop |

---

### Tab 7: 🗺️ District Soil Map
| Visualization | Insight |
|---|---|
| Top 20 districts bar chart | Districts with best micronutrient availability |
| Bottom 20 districts bar chart | Districts at risk of micronutrient deficiency |
| Distribution histogram | Shows if deficiency is widespread or localized |

**Key insight:** Zinc deficiency is widespread across Indian districts — a known national agricultural problem confirmed by the data.

---

## 5. Instructor Q&A

### A. Project Fundamentals

**Q1. What is the core problem this project solves?**
> Indian farmers make crop selection decisions without data, leading to wrong crops for the soil, excess fertilizers, nutrient-depleted soils, and poor yields. Our system provides data-driven recommendations for crop selection, fertilizer usage, and rotation planning.

**Q2. What is data mining? How does your project use it?**
> Data mining is the process of discovering patterns, correlations, and insights from large datasets using statistical and ML techniques. Our project applies:
> - **Classification** (Random Forest) to predict crop suitability
> - **Clustering** (K-Means) to group agriculturally similar regions
> - **Association/pattern discovery** through fertilizer gap analysis and rotation scoring
> - **Trend analysis** through historical yield visualization

**Q3. What datasets did you use and where are they from?**
> 5 active datasets: `Crop_recommendation.csv` (Kaggle, 2200 rows), `master_crop_df.csv` (aggregated, 22 crops), `crop_yield.csv` (Govt data, 19689 rows, 1997–2020), `soil_district_df.csv` (Soil Health Cards), `Fertilizer Prediction.csv` (Kaggle). Sources include Kaggle, data.gov.in, Soil Health Card portal, and FAO.

---

### B. Machine Learning

**Q4. Why did you choose Random Forest over other classifiers?**
> Random Forest was chosen because:
> 1. It handles non-linear relationships (soil-crop relationship is not linear)
> 2. It is robust to outliers and noisy sensor data
> 3. It provides feature importance out-of-the-box
> 4. It requires no feature scaling (unlike SVM or KNN)
> 5. It generalizes well with small datasets using bagging
> 6. On this dataset it achieves ~98% cross-validation accuracy

**Q5. What is bagging? How does Random Forest use it?**
> Bagging (Bootstrap Aggregating) trains each decision tree on a different random sample (with replacement) of the training data. This reduces variance and overfitting. Random Forest additionally selects a random subset of features at each split, further decorrelating the trees.

**Q6. What is `predict_proba` and why do you use it instead of `predict`?**
> `predict_proba` returns the fraction of trees in the forest that voted for each class, giving a confidence percentage. We use it to show "Top 3 crops with confidence %", which is more useful than a single hard prediction — a farmer seeing "Rice: 62%, Maize: 28%" knows they have options.

**Q7. What are the 7 input features for the crop model?**
> Nitrogen (N), Phosphorous (P), Potassium (K), Temperature, Humidity, pH, Rainfall.

**Q8. What does the feature importance chart tell us?**
> It shows which features contribute most to the model's decisions. Typically, rainfall, humidity, and K are the strongest predictors. Features with low importance (like P in some crops) don't vary much across classes.

**Q9. How many classes does your classifier handle?**
> 22 crop classes: apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon.

**Q10. Did you split the data into train/test sets?**
> For the demo dashboard, the model is trained on all 2,200 samples for maximum accuracy in real use. In our notebook evaluation, we used an 80/20 train-test split. Cross-validation accuracy is ~98–99%. With 100 balanced samples per class, the dataset is clean and well-distributed.

---

### C. Clustering

**Q11. What is K-Means clustering?**
> K-Means partitions n data points into k clusters by minimizing within-cluster sum of squared distances. It iteratively assigns each point to the nearest centroid and recomputes centroids until convergence.

**Q12. How did you choose k (number of clusters)?**
> We allow the user to interactively choose k (2–6). For the default k=4, it creates natural agricultural zones: tropical high-humidity crops, dry/arid crops, moderate-climate crops, and high-rainfall fruit crops. The elbow method could be used formally.

**Q13. Why did you apply StandardScaler before clustering?**
> K-Means uses Euclidean distance. Without scaling, features with large ranges (e.g., N: 0–150, rainfall: 20–300) would dominate over features with small ranges (pH: 3–10). StandardScaler normalizes all features to mean=0, std=1 so each feature contributes equally.

**Q14. What is PCA and why is it used here?**
> PCA (Principal Component Analysis) reduces the 7-dimensional feature space to 2D for visualization. It finds the directions of maximum variance. The 2D scatter plot preserves as much of the original structure as possible. Note: PCA is only for visualization — the actual clustering happens in 7D.

**Q15. What does it mean if two crops appear close in the PCA scatter plot?**
> They have similar soil and climate requirements. A farmer who can grow one can likely grow the other in the same region, which helps with crop diversification.

---

### D. Algorithms & Data Processing

**Q16. How does the crop rotation scoring work?**
> We score rotation candidates using:
> `score = 0.65 × NPK_distance_normalized - 0.35 × climate_distance_normalized`
> Higher NPK distance = more complementary (soil recovery). Lower climate distance = more feasible to grow in the same region. The weights (0.65/0.35) prioritize soil health recovery while maintaining climate compatibility.

**Q17. What is the fertilizer gap analysis?**
> The user inputs current soil N, P, K levels. We compare these against the ideal values for the selected crop from `master_crop_df`. `Gap = Ideal − Current`. If gap > 5 → deficient (add fertilizer). If gap < -5 → excess (reduce application). This directly addresses the synopsis problem of "overuse or misuse of fertilizers."

**Q18. What is OLS regression? Where do you use it?**
> Ordinary Least Squares fits a line `y = β₀ + β₁x` minimizing `Σ(yᵢ - ŷᵢ)²`. We use it in the Yield tab to show the trend between fertilizer usage and crop yield, powered by the `statsmodels` library through Plotly Express.

**Q19. What preprocessing was done on the data?**
> - `LabelEncoder` to convert crop names to integers for RF training
> - `StandardScaler` to normalize features before K-Means
> - `dropna()` to handle missing values in visualizations
> - Median aggregation to build per-crop profiles from `Crop_recommendation.csv`
> - `groupby` + `mean()` for state-wise and year-wise trend aggregation

---

### E. Visualizations

**Q20. Why did you use a radar chart in the Crop Recommender?**
> Radar charts are ideal for comparing multi-dimensional profiles. The user can see at a glance which parameters (N, P, K, pH, temp, humidity, rainfall) match the ideal and which need adjustment — much clearer than a table.

**Q21. What does the NPK heatmap show?**
> Each row is a crop, each column is N, P, or K. Color intensity shows requirement level. This makes it easy to spot which crops are nutrient-intensive and which are light feeders — useful for planning on nutrient-poor soils.

**Q22. Why show Top 20 and Bottom 20 districts in the Soil Map?**
> This directly addresses the synopsis objective of "difficulty in understanding regional agricultural patterns." Top 20 shows where a micronutrient is abundant; Bottom 20 shows districts at risk of deficiency that need soil amendment.

---

### F. Architecture & Technology

**Q23. What technology stack did you use?**
> - **Frontend/App:** Streamlit (Python web app framework)
> - **Data processing:** Pandas, NumPy
> - **Machine learning:** Scikit-learn (Random Forest, KMeans, PCA, StandardScaler, LabelEncoder)
> - **Visualizations:** Plotly Express + Plotly Graph Objects
> - **Statistics:** Statsmodels (OLS trendline)

**Q24. Why Streamlit instead of a traditional web app?**
> Streamlit lets us build interactive data science dashboards entirely in Python without HTML/CSS/JS. It integrates naturally with Pandas and Scikit-learn, making development faster. For a data mining project, it's the standard choice.

**Q25. How is model training handled efficiently in the app?**
> We use `@st.cache_resource` for the trained model — it trains once on startup and is cached across all user sessions. `@st.cache_data` caches data loading and transformations. This ensures the app is responsive even with 2,200 training samples and 19,689 yield records.

**Q26. Why `@st.cache_resource` for the model and `@st.cache_data` for data?**
> `@st.cache_resource` is for shared objects (ML models, DB connections) that should not be copied between sessions. `@st.cache_data` is for data (DataFrames, arrays) that can be safely serialized and copied per session.

---

### G. Results & Insights

**Q27. What is the most important insight from your system?**
> The fertilizer gap analysis reveals that most crops being grown in Indian conditions show N-deficiency in practice. Combined with the rotation planner — which suggests legumes after N-heavy crops — farmers can naturally reduce synthetic nitrogen input and improve soil health.

**Q28. What does the yield trend analysis show?**
> Wheat and Rice have shown steady yield improvement from 1997–2020 due to Green Revolution varieties and increased fertilizer use. However, many traditional crops show stagnant yields, suggesting lack of modern inputs or breeding improvements.

**Q29. What is the significance of the clustering result?**
> Clustering reveals 4 natural agricultural zones among the 22 crops. This aligns with India's agro-climatic zones. Crops within a cluster can substitute each other, enabling diversification without changing farming infrastructure.

**Q30. What is yield efficiency and what does it indicate?**
> Yield efficiency = production / area. Coconut shows extremely high yield efficiency (it's measured in nuts, not kg, so the scale differs). Among comparable crops, maize, rice, and wheat have the best efficiency. Low-efficiency crops need better inputs or may not be suitable for large-scale cultivation.

---

### H. Limitations & Future Work

**Q31. What are the limitations of your system?**
> 1. `master_crop_df.csv` has only 22 crops — real India grows 100+ crops
> 2. No real-time sensor data (soil NPK input is manual)
> 3. Crop_recommendation.csv covers mostly South Asian crops
> 4. Rotation logic is heuristic, not a learned model
> 5. No geospatial map visualization (3D map from synopsis not yet implemented)

**Q32. How would you extend this project?**
> 1. Integrate IoT soil sensors for real-time NPK readings
> 2. Add a trained yield prediction regression model (RF Regressor on crop_yield.csv)
> 3. Implement 3D geospatial map using Pydeck or Folium with district-level overlays
> 4. Train a rotation model using sequence patterns from historical crop data
> 5. Add more crops using FAO and ICAR datasets
> 6. Mobile app interface for farmers using Streamlit Cloud

**Q33. Why didn't you implement the 3D geospatial map from the synopsis?**
> District-level lat/long coordinates are required to plot on a map, which are not present in the current datasets. With the `soil_district_df.csv`, we would need to geocode each district name. This is a future extension — the current dashboard shows Top/Bottom district analysis as an equivalent insight.

**Q34. What would a yield prediction model look like?**
> A Random Forest Regressor trained on `crop_yield.csv` with features: Crop (encoded), State (encoded), Season (encoded), Annual_Rainfall, Fertilizer, Pesticide → predict Yield. This would allow farmers to estimate expected yield before planting.

---

### I. Evaluation

**Q35. How accurate is your crop recommendation model?**
> On 5-fold cross-validation, Random Forest achieves ~98% accuracy on `Crop_recommendation.csv`. The dataset is clean and well-balanced (100 samples per class), so high accuracy is expected. Real-world accuracy would be lower due to measurement noise in field soil samples.

**Q36. How would you evaluate the clustering results?**
> Using the **Silhouette Score** — measures how similar a point is to its own cluster vs other clusters. Score ranges from -1 to 1; higher is better. The elbow method on Within-Cluster Sum of Squares (WCSS) helps pick optimal k.

**Q37. What evaluation metrics would you use for a yield regression model?**
> RMSE (Root Mean Squared Error), MAE (Mean Absolute Error), and R² (coefficient of determination). R² close to 1 = model explains most variance in yield.

---

### J. Data Mining Concepts

**Q38. What type of data mining task is crop recommendation?**
> **Classification** — supervised learning where we learn a mapping from input features (N, P, K, temperature, humidity, pH, rainfall) to a discrete output class (crop name).

**Q39. What type of data mining task is region clustering?**
> **Clustering** — unsupervised learning where we discover natural groupings in data without predefined labels.

**Q40. What is the difference between supervised and unsupervised learning in your project?**
> - **Supervised (RF Classifier):** Training data has labels (crop names). The model learns the relationship between features and the label.
> - **Unsupervised (K-Means):** No labels. The algorithm finds structure in the data based on similarity of feature values.

**Q41. What is overfitting? How does Random Forest prevent it?**
> Overfitting is when a model memorizes training data and performs poorly on new data. Random Forest prevents it via:
> 1. **Bagging** — each tree sees only a random subset of data
> 2. **Feature randomness** — each split uses a random subset of features
> 3. **Averaging** — the ensemble averages out individual tree errors

**Q42. What is the curse of dimensionality? Is it relevant here?**
> With many dimensions, data becomes sparse and distance metrics lose meaning. Here we have 7 features and 2,200 samples — well within a safe ratio. StandardScaling helps ensure no single dimension dominates.

**Q43. Why is data preprocessing important? What did you do?**
> Raw data is noisy, on different scales, and may have missing values. We:
> - Normalized features (StandardScaler) for K-Means
> - Label-encoded crop names for RF
> - Handled missing values with `dropna()`
> - Aggregated 2,200 individual records to 22 crop median profiles for visualization

**Q44. What is the difference between correlation and causation in your fertilizer-yield chart?**
> The OLS trendline shows a **correlation** between fertilizer use and yield — states that use more fertilizer tend to have higher yields. But this doesn't mean fertilizer alone causes yield increase. Soil type, rainfall, crop variety, and farming practices also contribute. Correlation ≠ causation.

---

## 6. Quick Facts to Remember

| Item | Value |
|---|---|
| ML Model | Random Forest (150 trees) |
| Training Accuracy | ~98% (cross-validation) |
| Training Samples | 2,200 (22 crops × 100 each) |
| Input Features | 7 (N, P, K, temp, humidity, pH, rainfall) |
| Output Classes | 22 crops |
| Clustering Algorithm | K-Means (default k=4) |
| Dimensionality Reduction | PCA (7D → 2D for visualization) |
| Yield Records | 19,689 rows, 30 states, 1997–2020 |
| Districts in Soil Map | Varies by micronutrient availability |
| App Framework | Streamlit |
| Visualization Library | Plotly |
