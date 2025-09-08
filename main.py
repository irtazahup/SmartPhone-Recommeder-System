import streamlit as st
import pandas as pd
import numpy as np
import random

# --- Load and Prepare Data ---
df = pd.read_csv("smartphones_cleaned_v6.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Convert boolean columns to proper boolean type
boolean_columns = ['has_5g', 'has_nfc', 'has_ir_blaster', 'fast_charging_available']
for col in boolean_columns:
    if col in df.columns:
        df[col] = df[col].map({'TRUE': True, 'FALSE': False, True: True, False: False})

# Fill missing values
df['rating'] = df['rating'].fillna(df['rating'].median())
df['processor_brand'] = df['processor_brand'].fillna(df['processor_brand'].mode()[0])
df['num_cores'] = df['num_cores'].fillna(df['num_cores'].median())
df['fast_charging'] = df['fast_charging'].fillna(df['fast_charging'].median())
df['primary_camera_front'] = df['primary_camera_front'].fillna(df['primary_camera_front'].median())
df['processor_speed'] = df['processor_speed'].fillna(df['processor_speed'].median())
df['battery_capacity'] = df['battery_capacity'].fillna(df['battery_capacity'].median())
df['num_front_cameras'] = df['num_front_cameras'].fillna(df['num_front_cameras'].mode()[0])
df = df.drop(columns=["extended_upto"], errors="ignore")

# --- Utility Functions ---
def normalize(series):
    return (series - series.min()) / (series.max() - series.min())

def recommend_case_based(df, usage_list, budget):
    weight_map = {
        "Gaming": {"performance": 0.5, "battery": 0.3},
        "Photography": {"camera": 0.6},
        "Battery Life": {"battery": 0.6},
        "Multitasking": {"performance": 0.6},
        "Personal Use": {"price_sensitivity": 0.4}
    }

    weights = {"battery": 0, "camera": 0, "performance": 0, "price_sensitivity": 0.1}

    for use in usage_list:
        for feature, val in weight_map.get(use, {}).items():
            weights[feature] += val

    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    filtered = df[df["price"] <= budget].copy()
    filtered["battery_score"] = normalize(filtered["battery_capacity"])
    filtered["camera_score"] = normalize(filtered["primary_camera_rear"])
    filtered["performance_score"] = (
        normalize(filtered["num_cores"]) * 0.5 +
        normalize(filtered["processor_speed"]) * 0.5
    )
    filtered["price_score"] = 1 - normalize(filtered["price"])

    filtered["final_score"] = (
        weights.get("battery", 0) * filtered["battery_score"] +
        weights.get("camera", 0) * filtered["camera_score"] +
        weights.get("performance", 0) * filtered["performance_score"] +
        weights.get("price_sensitivity", 0) * filtered["price_score"]
    )

    return filtered.sort_values(by="final_score", ascending=False).head(5)

def recommend_content_based(df, specs, top_n=5, novelty_boost=True):
    distances = []
    for idx, row in df.iterrows():
        distance = 0
        count = 0
        for feature, target_value in specs.items():
            if target_value is None:
                continue
            # Handle boolean features first
            if feature in ['has_5g', 'has_nfc', 'has_ir_blaster', 'fast_charging_available']:
                if bool(row[feature]) != bool(target_value):
                    distance += 1
                count += 1
            # Handle numeric features
            elif pd.api.types.is_numeric_dtype(df[feature]):
                feature_range = df[feature].max() - df[feature].min()
                if feature_range == 0:
                    feature_range = 1
                feature_distance = abs(float(row[feature]) - float(target_value)) / feature_range
                distance += feature_distance
                count += 1
            # Handle categorical features
            else:
                if str(row[feature]).lower() != str(target_value).lower():
                    distance += 1
                count += 1
        if count > 0:
            distances.append((idx, distance / count))
    distances.sort(key=lambda x: x[1])
    # Use a large candidate pool for boosting
    top_indices = [idx for idx, _ in distances[:max(top_n*10, 50)]]
    result = df.loc[top_indices].copy()

    if novelty_boost:
        pop = df['model'].value_counts()
        result['novelty_score'] = result['model'].apply(lambda m: 1 - (pop.get(m, 0) / pop.max()))
        result['final_score'] = result.apply(lambda row: (distances[top_indices.index(row.name)][1] - 1.0 * row['novelty_score']), axis=1)
        result = result.sort_values('final_score', ascending=True).head(top_n-1)
        # Always inject a random rare phone for the last slot (guaranteed)
        rare_phones = pop[pop <= pop.quantile(0.2)].index.tolist()
        rare_phones = [m for m in rare_phones if m not in result['model'].tolist()]
        if rare_phones:
            random_rare = df[df['model'].isin(rare_phones)].sample(1)
            result = pd.concat([result, random_rare]).head(top_n)
        else:
            # If no rare phones, just add a random phone not in result
            not_in_result = df[~df['model'].isin(result['model'].tolist())]
            if not_in_result.shape[0] > 0:
                result = pd.concat([result, not_in_result.sample(1)]).head(top_n)
    else:
        result = result.head(top_n)
    return result.reset_index(drop=True)

def recommend_hybrid(df, usage, specs, alpha=0.5, novelty_boost=True):
    budget = specs.get("price", df["price"].max())
    case_recs = recommend_case_based(df, usage, budget)
    content_recs = recommend_content_based(df, specs, top_n=15, novelty_boost=novelty_boost)

    case_recs = case_recs.set_index("model")
    content_recs = content_recs.set_index("model")

    union_models = set(case_recs.index).union(content_recs.index)
    final_scores = {}
    pop = df['model'].value_counts()
    for model in union_models:
        case_score = case_recs.loc[model]["final_score"] if model in case_recs.index else 0
        content_score = 1 - (content_recs.index.get_loc(model) / len(content_recs)) if model in content_recs.index else 0
        novelty_score = 1 - (pop.get(model, 0) / pop.max())
        final_scores[model] = alpha * case_score + (1 - alpha) * content_score + 1.0 * novelty_score

    top_models = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:4]
    result_df = df[df["model"].isin([m for m, _ in top_models])]
    # Always inject a random rare phone for the last slot (guaranteed)
    rare_phones = pop[pop <= pop.quantile(0.2)].index.tolist()
    rare_phones = [m for m in rare_phones if m not in result_df['model'].tolist()]
    if rare_phones:
        random_rare = df[df['model'].isin(rare_phones)].sample(1)
        result_df = pd.concat([result_df, random_rare]).head(5)
        final_model_list = [m for m, _ in top_models] + [random_rare.iloc[0]['model']]
    else:
        not_in_result = df[~df['model'].isin(result_df['model'].tolist())]
        if not_in_result.shape[0] > 0:
            random_rare = not_in_result.sample(1)
            result_df = pd.concat([result_df, random_rare]).head(5)
            final_model_list = [m for m, _ in top_models]
    return result_df.set_index("model").loc[final_model_list].reset_index()

# --- Evaluation Metrics ---
def diversity(recommendations, features=["brand_name", "price", "battery_capacity", "primary_camera_rear"]):
    if len(recommendations) < 2:
        return 0.0
    distances = []
    for i in range(len(recommendations)):
        for j in range(i+1, len(recommendations)):
            d = 0
            count = 0
            for f in features:
                if pd.api.types.is_numeric_dtype(recommendations[f]):
                    rng = recommendations[f].max() - recommendations[f].min()
                    if rng == 0:
                        continue
                    d += abs(recommendations.iloc[i][f] - recommendations.iloc[j][f]) / rng
                    count += 1
                elif recommendations[f].dtype == object:
                    d += 0 if recommendations.iloc[i][f] == recommendations.iloc[j][f] else 1
                    count += 1
            if count > 0:
                distances.append(d / count)
    return sum(distances) / len(distances) if distances else 0.0

def coverage(all_recommended, total_items):
    return len(set(all_recommended)) / total_items if total_items > 0 else 0.0

def novelty(recommendations, df):
    # Novelty: 1 - (popularity of recommended items / max popularity)
    # Here, popularity is how many times a model appears in the dataset (proxy for popularity)
    pop = df["model"].value_counts()
    max_pop = pop.max() if not pop.empty else 1
    if len(recommendations) == 0:
        return 0.0
    novelty_scores = [1 - (pop.get(m, 0) / max_pop) for m in recommendations["model"]]
    return sum(novelty_scores) / len(novelty_scores)

def redundancy(all_recommended):
    # Redundancy: fraction of repeated recommendations
    if not all_recommended:
        return 0.0
    return 1 - (len(set(all_recommended)) / len(all_recommended))

# --- Streamlit UI ---
st.set_page_config(page_title="Hybrid Smartphone Recommender", layout="wide")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        border: none;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .feature-section {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Header with emoji and description
st.title("📱Smartphone Recommender System")
st.markdown("""
    Find your perfect smartphone match! Choose your preferred recommendation mode and specify your requirements.
    Our AI-powered system will help you discover the best smartphones that match your needs.
""")

# Recommendation Mode Selection
st.markdown("### 🎯 Select Recommendation Mode")
mode = st.radio("", ["Use Case-Based", "Feature-Based", "Hybrid", "Evaluation"], horizontal=True, label_visibility="collapsed")

usage = []
specs = {}

if mode in ["Use Case-Based", "Hybrid"]:
    st.markdown("### 🎮 Use Case Selection")
    st.markdown("Select your primary use cases to get personalized recommendations.")
    usage = st.multiselect("",
                           ["Gaming", "Photography", "Personal Use", "Multitasking", "Battery Life"],
                           default=["Personal Use"],
                           label_visibility="collapsed")
    
    st.markdown("### 💰 Budget Range")
    budget = st.slider("Maximum Budget (PKR):", 20000, 200000, 80000, 5000,
                      help="Set your maximum budget for the smartphone")
    specs["price"] = budget

if mode in ["Feature-Based", "Hybrid"]:
    st.markdown("### 📋 Feature Specifications")
    st.markdown("Specify your desired features. You can select as many or as few as you want.")
    
    # Basic Features Section
    st.markdown("#### 🔧 Basic Features")
    col1, col2, col3 = st.columns(3)
    with col1:
        ram = st.selectbox("RAM (GB):", [None] + sorted(df["ram_capacity"].unique().tolist()),
                          help="Select your preferred RAM capacity")
        specs["ram_capacity"] = ram
    with col2:
        storage = st.selectbox("Storage (GB):", [None] + sorted(df["internal_memory"].unique().tolist()),
                             help="Select your preferred storage capacity")
        specs["internal_memory"] = storage
    with col3:
        camera = st.slider("Rear Camera (MP):", int(df["primary_camera_rear"].min()), int(df["primary_camera_rear"].max()), None, step=1,
                          help="Select your desired rear camera resolution")
        specs["primary_camera_rear"] = camera if camera > 0 else None

    # Display Features Section
    st.markdown("#### 📱 Display & Battery")
    col1, col2 = st.columns(2)
    with col1:
        battery = st.slider("Battery (mAh):", int(df["battery_capacity"].min()), int(df["battery_capacity"].max()), None, 100,
                           help="Select your desired battery capacity")
        specs["battery_capacity"] = battery if battery > 0 else None
    with col2:
        screen = st.slider("Screen Size (inches):", float(df["screen_size"].min()), float(df["screen_size"].max()), None, 0.1,
                          help="Select your preferred screen size")
        specs["screen_size"] = screen if screen > 0 else None

    # Advanced Features Section
    st.markdown("#### ⚡ Advanced Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("##### Performance")
        refresh_rate = st.selectbox("Refresh Rate (Hz):", [None] + sorted(df["refresh_rate"].unique().tolist()),
                                  help="Select your desired screen refresh rate")
        specs["refresh_rate"] = refresh_rate
        
        processor = st.selectbox("Processor Brand:", [None] + sorted(df["processor_brand"].unique().tolist()),
                               help="Select your preferred processor brand")
        specs["processor_brand"] = processor
        
        cores = st.selectbox("Number of Cores:", [None] + sorted(df["num_cores"].unique().tolist()),
                           help="Select your desired number of processor cores")
        specs["num_cores"] = cores
    
    with col2:
        st.markdown("##### Camera & Charging")
        processor_speed = st.slider("Processor Speed (GHz):", float(df["processor_speed"].min()), float(df["processor_speed"].max()), None, 0.1,
                                  help="Select your desired processor speed")
        specs["processor_speed"] = processor_speed if processor_speed > 0 else None
        
        front_camera = st.slider("Front Camera (MP):", int(df["primary_camera_front"].min()), int(df["primary_camera_front"].max()), None, step=1,
                               help="Select your desired front camera resolution")
        specs["primary_camera_front"] = front_camera if front_camera > 0 else None
        
        fast_charging = st.slider("Fast Charging (W):", int(df["fast_charging"].min()), int(df["fast_charging"].max()), None, step=1,
                                help="Select your desired fast charging speed")
        specs["fast_charging"] = fast_charging if fast_charging > 0 else None
    
    with col3:
        st.markdown("##### Connectivity")
        has_5g = st.checkbox("5G Support", help="Enable if you want 5G connectivity")
        specs["has_5g"] = bool(has_5g) if has_5g else None
        
        has_nfc = st.checkbox("NFC Support", help="Enable if you want NFC functionality")
        specs["has_nfc"] = bool(has_nfc) if has_nfc else None
        
        has_ir = st.checkbox("IR Blaster", help="Enable if you want IR blaster functionality")
        specs["has_ir_blaster"] = bool(has_ir) if has_ir else None

    # Remove None values from specs
    specs = {k: v for k, v in specs.items() if v is not None}

# Recommendation Button
st.markdown("---")
if mode == "Use Case-Based":
    if st.button("🔍 Get Recommendations", use_container_width=True):
        results = recommend_case_based(df, usage, budget)
        st.markdown("### 📱 Top Recommendations")
        for idx, row in results.iterrows():
            with st.expander(f"📱 {row['brand_name']} {row['model']} - PKR {int(row['price']):,}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 📊 Key Specifications")
                    st.markdown(f"- 🔋 Battery: {int(row['battery_capacity'])} mAh")
                    st.markdown(f"- 📸 Rear Camera: {row['primary_camera_rear']} MP")
                    st.markdown(f"- ⚙ Processor: {row['processor_brand']}, {row['num_cores']} cores @ {row['processor_speed']} GHz")
                with col2:
                    st.markdown("#### 💾 Memory & Display")
                    st.markdown(f"- 💾 RAM: {row['ram_capacity']} GB, Storage: {row['internal_memory']} GB")
                    st.markdown(f"- 📱 Screen: {row['screen_size']}\" | {row['refresh_rate']}Hz")
                    st.markdown(f"- ⭐ Rating: {row['rating']:.1f}/5")
                
                # Additional Features
                st.markdown("#### 🔍 Additional Features")
                features = []
                if row['has_5g']: features.append("5G")
                if row['has_nfc']: features.append("NFC")
                if row['has_ir_blaster']: features.append("IR Blaster")
                if row['fast_charging_available']: features.append(f"Fast Charging ({row['fast_charging']}W)")
                
                if features:
                    st.markdown("- " + " | ".join(features))
                else:
                    st.markdown("No additional features specified")

elif mode == "Feature-Based":
    if st.button("🔍 Get Recommendations", use_container_width=True):
        results = recommend_content_based(df, specs, top_n=5)
        st.markdown("### 📱 Top Recommendations")
        for idx, row in results.iterrows():
            with st.expander(f"📱 {row['brand_name']} {row['model']} - PKR {int(row['price']):,}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 📊 Key Specifications")
                    st.markdown(f"- 🔋 Battery: {int(row['battery_capacity'])} mAh")
                    st.markdown(f"- 📸 Rear Camera: {row['primary_camera_rear']} MP")
                    st.markdown(f"- ⚙ Processor: {row['processor_brand']}, {row['num_cores']} cores @ {row['processor_speed']} GHz")
                with col2:
                    st.markdown("#### 💾 Memory & Display")
                    st.markdown(f"- 💾 RAM: {row['ram_capacity']} GB, Storage: {row['internal_memory']} GB")
                    st.markdown(f"- 📱 Screen: {row['screen_size']}\" | {row['refresh_rate']}Hz")
                    st.markdown(f"- ⭐ Rating: {row['rating']:.1f}/5")
                
                # Additional Features
                st.markdown("#### 🔍 Additional Features")
                features = []
                if row['has_5g']: features.append("5G")
                if row['has_nfc']: features.append("NFC")
                if row['has_ir_blaster']: features.append("IR Blaster")
                if row['fast_charging_available']: features.append(f"Fast Charging ({row['fast_charging']}W)")
                
                if features:
                    st.markdown("- " + " | ".join(features))
                else:
                    st.markdown("No additional features specified")

elif mode == "Hybrid":
    if st.button("🔍 Get Recommendations", use_container_width=True):
        results = recommend_hybrid(df, usage, specs, alpha=0.5)
        st.markdown("### 📱 Top Recommendations")
        for idx, row in results.iterrows():
            with st.expander(f"📱 {row['brand_name']} {row['model']} - PKR {int(row['price']):,}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 📊 Key Specifications")
                    st.markdown(f"- 🔋 Battery: {int(row['battery_capacity'])} mAh")
                    st.markdown(f"- 📸 Rear Camera: {row['primary_camera_rear']} MP")
                    st.markdown(f"- ⚙ Processor: {row['processor_brand']}, {row['num_cores']} cores @ {row['processor_speed']} GHz")
                with col2:
                    st.markdown("#### 💾 Memory & Display")
                    st.markdown(f"- 💾 RAM: {row['ram_capacity']} GB, Storage: {row['internal_memory']} GB")
                    st.markdown(f"- 📱 Screen: {row['screen_size']}\" | {row['refresh_rate']}Hz")
                    st.markdown(f"- ⭐ Rating: {row['rating']:.1f}/5")
                
                # Additional Features
                st.markdown("#### 🔍 Additional Features")
                features = []
                if row['has_5g']: features.append("5G")
                if row['has_nfc']: features.append("NFC")
                if row['has_ir_blaster']: features.append("IR Blaster")
                if row['fast_charging_available']: features.append(f"Fast Charging ({row['fast_charging']}W)")
                
                if features:
                    st.markdown("- " + " | ".join(features))
                else:
                    st.markdown("No additional features specified")

elif mode == "Evaluation":
    st.markdown("### 📊 Recommendation System Evaluation")
    run_eval = st.button("🚀 Run Evaluation", use_container_width=True)
    if run_eval:
        n_queries = 50  # Faster evaluation
        k = 5
        all_case, all_content, all_hybrid = [], [], []
        div_case, div_content, div_hybrid = [], [], []
        nov_case, nov_content, nov_hybrid = [], [], []
        debug_logs = []
        for qidx in range(n_queries):
            budget = random.randint(int(df["price"].min()), int(df["price"].max()))
            usage = random.sample(["Gaming", "Photography", "Personal Use", "Multitasking", "Battery Life"], k=2)
            specs = {
                "ram_capacity": random.choice(df["ram_capacity"].unique()),
                "battery_capacity": random.choice(df["battery_capacity"].unique()),
                "primary_camera_rear": random.choice(df["primary_camera_rear"].unique()),
            }
            rec_case = recommend_case_based(df, usage, budget).head(k)
            rec_content = recommend_content_based(df, specs, top_n=k)
            rec_hybrid = recommend_hybrid(df, usage, specs, alpha=0.5).head(k)
            all_case.extend(rec_case["model"].tolist())
            all_content.extend(rec_content["model"].tolist())
            all_hybrid.extend(rec_hybrid["model"].tolist())
            div_case.append(diversity(rec_case))
            div_content.append(diversity(rec_content))
            div_hybrid.append(diversity(rec_hybrid))
            nov_case.append(novelty(rec_case, df))
            nov_content.append(novelty(rec_content, df))
            nov_hybrid.append(novelty(rec_hybrid, df))
            # Debug log for this query
            debug_logs.append({
                'query': qidx+1,
                'usage': usage,
                'budget': budget,
                'specs': specs,
                'case_based': rec_case['model'].tolist(),
                'content_based': rec_content['model'].tolist(),
                'hybrid': rec_hybrid['model'].tolist(),
                'unique_case_so_far': list(set(all_case)),
                'unique_content_so_far': list(set(all_content)),
                'unique_hybrid_so_far': list(set(all_hybrid)),
            })
        total_items = df["model"].nunique()
        metrics = {
            "Diversity": [sum(div_case)/len(div_case), sum(div_content)/len(div_content), sum(div_hybrid)/len(div_hybrid)],
            "Coverage": [coverage(all_case, total_items), coverage(all_content, total_items), coverage(all_hybrid, total_items)],
            "Novelty": [sum(nov_case)/len(nov_case), sum(nov_content)/len(nov_content), sum(nov_hybrid)/len(nov_hybrid)],
            "Redundancy": [redundancy(all_case), redundancy(all_content), redundancy(all_hybrid)]
        }
        metrics_df = pd.DataFrame(metrics, index=["Case-Based", "Content-Based", "Hybrid"])
        st.dataframe(metrics_df.style.format("{:.2f}"))
        st.markdown("""
        *Metric Explanations:*
        - *Diversity*: Higher means more varied recommendations.
        - *Coverage*: Higher means more of your catalog is recommended.
        - *Novelty*: Higher means less popular (more surprising) phones are recommended.
        - *Redundancy*: Lower means less repetition in recommendations.
        """)
        # Debug output
        with st.expander("🔍 Show Evaluation Debug Log (per query)"):
            for log in debug_logs:
                st.markdown(f"*Query {log['query']}*")
                st.markdown(f"- Usage: {log['usage']}")
                st.markdown(f"- Budget: {log['budget']}")
                st.markdown(f"- Specs: {log['specs']}")
                st.markdown(f"- Case-Based: {log['case_based']}")
                st.markdown(f"- Content-Based: {log['content_based']}")
                st.markdown(f"- Hybrid: {log['hybrid']}")
                st.markdown(f"- Unique Case-Based so far: {len(log['unique_case_so_far'])}")
                st.markdown(f"- Unique Content-Based so far: {len(log['unique_content_so_far'])}")
                st.markdown(f"- Unique Hybrid so far: {len(log['unique_hybrid_so_far'])}")
                st.markdown("---")