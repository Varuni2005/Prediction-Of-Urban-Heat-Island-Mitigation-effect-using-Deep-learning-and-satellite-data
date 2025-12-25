import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from folium.raster_layers import ImageOverlay
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from tensorflow.keras.models import load_model
import joblib
import seaborn as sns
from geopy.geocoders import Nominatim
import json 

# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------
st.set_page_config(page_title=" Bangalore UHI Predictor", layout="wide")

# --------------------------------------------------
# GLOBAL STYLING
# --------------------------------------------------
st.markdown("""
    <style>
    /* Background gradient */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        color: white;
    }

    [data-testid="stSidebar"] {
        background-color: rgba(15, 32, 39, 0.96);
        color: white;
        border-right: 2px solid rgba(255, 255, 255, 0.1);
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #90e0ef !important;
        font-family: 'Poppins', sans-serif;
        text-shadow: 1px 1px 6px rgba(0, 0, 0, 0.5);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #00b4d8, #0077b6);
        color: white;
        border-radius: 12px;
        font-weight: bold;
        border: none;
        height: 3em;
        transition: 0.3s;
        box-shadow: 0 2px 8px rgba(0,0,0,0.4);
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #0077b6, #023e8a);
        transform: scale(1.03);
    }

    /* Metrics */
    [data-testid="stMetricLabel"] {
        color: #90e0ef !important;
        font-size: 1.1rem;
        font-weight: 700;
    }
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 2.2rem;
    }
    .stMetricDelta {
        color: #70e000 !important;
        font-weight: 700;
    }

    /* Inputs */
    label, .stNumberInput label, .stSelectbox label, .stTextInput label {
        color: #caf0f8 !important;
        font-weight: 600;
        font-size: 1rem;
    }

    /* Tables */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 0 18px rgba(0,0,0,0.3);
        margin-top: 1rem;
        background-color: rgba(255, 255, 255, 0.1);
    }
   
    /* Expanders */
    .stExpander {
        background-color: rgba(0, 0, 0, 0.3);
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.1);
    }

    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(90deg, #90e0ef, #48cae4);
        color: black !important;
        border-radius: 10px;
        font-weight: 600;
    }

    .stDownloadButton > button:hover {
        background: linear-gradient(90deg, #00b4d8, #0096c7);
        color: white !important;
    }

    /* Divider lines */
    hr, .stDivider {
        border-color: rgba(255,255,255,0.2);
    }
    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.image("C:/Users/PC/uhi_env/urbanheatisland/projects/notebooks/gettyimages-899271434-612x612.jpg", use_container_width=True)
    st.markdown("<h2 style='text-align:center;'>⚙️ Control Panel</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#ade8f4;'>Configure prediction settings below</p>", unsafe_allow_html=True)

    user_year = st.number_input("🗓️ Prediction Year", min_value=2025, max_value=2035, value=2025)
    month_choice = st.selectbox("📆 Select Month", list(range(1,13)), index=0)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.caption(" Using CNN + LSTM Hybrid Model")

# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------
st.markdown("<h1 style='text-align:center;'> Bengaluru Future LST Heatmap</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#caf0f8;'>Hybrid CNN + LSTM model for Urban Heat Island (UHI) prediction and visualization</p>", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODELS & SCALERS
# --------------------------------------------------
@st.cache_resource
def load_all_models():
    cnn_model = load_model("cnn_model.keras")
    lstm_model = load_model("regional_lstm_model.keras")
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    lstm_scaler = joblib.load("lstm_scaler.pkl")
    return cnn_model, lstm_model, scaler_X, scaler_y, lstm_scaler

cnn_model, lstm_model, scaler_X, scaler_y, lstm_scaler = load_all_models()

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------
@st.cache_data
def load_dataset():
    df = pd.read_csv("dataset_2020_2024.csv")
    return df

df = load_dataset()
FEATURES = ["tavg","tmin","tmax","prcp","pres","tsun","NDBI","NDVI","NDWI"]

# --------------------------------------------------
# LOAD LANDUSE DATASET
# --------------------------------------------------
@st.cache_data
def load_landuse_data():
    """Loads and preprocesses the GeoJSON data for quick landuse lookup."""
    try:
        with open("bengaluru_landuse.geojson", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        st.error("Land use GeoJSON file not found. Mitigation strategies will be based on indices only.")
        return pd.DataFrame()

    points_of_interest = []
    for feature in data['features']:
        props = feature.get('properties', {})
        geom = feature.get('geometry')
        
        if geom and geom['type'] == 'Point' and (props.get('landuse') or props.get('amenity') or props.get('natural') or props.get('leisure')):
            coords = geom['coordinates']
            points_of_interest.append({
                'lon': coords[0],
                'lat': coords[1],
                'landuse': props.get('landuse'),
                'amenity': props.get('amenity'),
                'natural': props.get('natural'),
                'leisure': props.get('leisure')
            })

    return pd.DataFrame(points_of_interest)

landuse_df = load_landuse_data()

# --------------------------------------------------
# MITIGATION STRATEGY FUNCTIONS
# --------------------------------------------------
def get_nearest_landuse_type(lat, lon, landuse_df):
    if landuse_df.empty:
        return "Unknown"
    
    temp_landuse_df = landuse_df.copy()
    temp_landuse_df["dist_sq"] = (temp_landuse_df["lat"] - lat)**2 + (temp_landuse_df["lon"] - lon)**2
    
    CLOSE_PROXIMITY_SQ = 0.000025 
    close_points = temp_landuse_df[temp_landuse_df["dist_sq"] < CLOSE_PROXIMITY_SQ]

    if not close_points.empty:
        nearest = close_points.loc[close_points["dist_sq"].idxmin()]
        if nearest.get('landuse'): return nearest['landuse']
        if nearest.get('natural'): return nearest['natural']
        if nearest.get('leisure'): return nearest['leisure']
        if nearest.get('amenity'): return nearest['amenity']
        
    return "residential_default" 

def suggest_mitigation(row, landuse_type):
    strategies = []
    
    if row['Predicted_LST'] > 25:
        strategies.append("🌡️ High Predicted LST (>25°C): Focus on overall temperature reduction.") 
    
    if row['NDVI'] < 0.3:
        strategies.append("🌱 Low NDVI (<0.3): **Prioritize massive afforestation/urban forestry initiatives.")
        
    if row['NDBI'] > 0.5:
        strategies.append("🏢 High NDBI (>0.5): Implement mandatory Cool Roofs/Pavements and use reflective building materials.")
        
    if row['NDWI'] < 0.2:
        strategies.append("💧 Low NDWI (<0.2): Introduce **water features (ponds/fountains) or restore water bodies for evaporative cooling.")

    landuse_type_lower = str(landuse_type).lower()
    
    if "residential" in landuse_type_lower or "commercial" in landuse_type_lower or "retail" in landuse_type_lower:
        strategies.append(f" Land Use ({landuse_type}): Focus on Vertical/Rooftop Gardens** and increasing street tree canopy cover.")
    elif landuse_type_lower in ["park", "garden", "cemetery", "leisure", "natural", "grass", "scrub"]:
        strategies.append(f" Land Use ({landuse_type}): Protect and expand existing green cover. Implement tree species with high evapotranspiration.")
    elif landuse_type_lower in ["water", "reservoir", "lake", "wetland"]:
        strategies.append(f" Land Use ({landuse_type}): Ensure water body restoration and protect riparian zones.")
    elif "industrial" in landuse_type_lower or "warehouse" in landuse_type_lower:
        strategies.append(f" Land Use ({landuse_type}): Implement Cool Roofs on large sheds and create green buffers.")
    elif landuse_type_lower == "residential_default" or landuse_type_lower == "unknown":
        strategies.append("Land Use (Unclassified): Adopt a mixed strategy of cool materials and community greening projects.")
    else:
        strategies.append(f"📍Land Use ({landuse_type}):Optimize public spaces with light-colored materials and shading structures.")

    if len(strategies) == 0:
        strategies.append("✅ Current LST and indices are moderate — maintain green and water features.")
        
    if len(strategies) > 1 and " High Predicted LST (>25°C): Focus on overall temperature reduction." in strategies and not (row['NDBI'] > 0.5 or row['NDVI'] < 0.3 or row['NDWI'] < 0.2):
         strategies.remove(" High Predicted LST (>25°C): Focus on overall temperature reduction.")

    return strategies

# -----------------------------------------------a---
# HYBRID PREDICTION LOGIC
# --------------------------------------------------
def predict_future_lst(user_year, user_months):
    df_lstm = df.groupby(['year','month'])[FEATURES].mean().reset_index()
    scaled_data = lstm_scaler.transform(df_lstm[FEATURES])

    n_steps = 12
    last_seq = scaled_data[-n_steps:]
    future_feats_scaled = []

    for _ in user_months:
        next_feat = lstm_model.predict(last_seq.reshape(1, n_steps, len(FEATURES)), verbose=0)[0]
        future_feats_scaled.append(next_feat)
        last_seq = np.vstack([last_seq[1:], next_feat])

    future_feats_inv = lstm_scaler.inverse_transform(np.array(future_feats_scaled))

    last_grid_features = df[df['year'] == 2024].groupby(['cx','cy','lat','lon'])[["NDVI","NDBI","NDWI"]].mean().reset_index()
    grids = last_grid_features[['cx','cy','lat','lon']].copy()

    all_records = []
    for i, month in enumerate(user_months):
        for _, row in grids.iterrows():
            record = {"cx": row["cx"], "cy": row["cy"], "lat": row["lat"], "lon": row["lon"],
                      "year": user_year, "month": month}
            for j, feat in enumerate(FEATURES[:6]):
                record[feat] = future_feats_inv[i, j]
            for k, feat in enumerate(FEATURES[6:]):
                base_val = last_grid_features.loc[
                    (last_grid_features.cx == row.cx) & (last_grid_features.cy == row.cy), feat
                ].values[0]
                record[feat] = base_val + np.random.normal(0, 0.01)
            all_records.append(record)

    future_df = pd.DataFrame(all_records)

    X_cnn_scaled = scaler_X.transform(future_df[FEATURES])
    X_cnn_scaled = X_cnn_scaled.reshape(X_cnn_scaled.shape[0], len(FEATURES), 1)
    y_pred_scaled = cnn_model.predict(X_cnn_scaled, verbose=0)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)

    future_df["Predicted_LST"] = y_pred.flatten()
    return future_df

# --------------------------------------------------
# HEATMAP GENERATOR 
# --------------------------------------------------
@st.cache_data
def generate_heatmap(df, month_choice):
    df_m = df[df["month"] == month_choice]
    if df_m.empty:
        raise ValueError("No rows for selected month")

    points = np.array(list(zip(df_m["lon"], df_m["lat"])))
    values = df_m["Predicted_LST"].values.astype(float)

    nx, ny = 400, 400
    grid_lon = np.linspace(df_m["lon"].min(), df_m["lon"].max(), nx)
    grid_lat = np.linspace(df_m["lat"].min(), df_m["lat"].max(), ny)
    grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat)

    grid_z = griddata(points, values, (grid_lon, grid_lat), method="linear")

    vmin = np.nanmin(grid_z)
    vmax = np.nanmax(grid_z)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("turbo")
    rgba_img = cmap(norm(grid_z))
    rgba_img[np.isnan(grid_z), 3] = 0.0

    fig, ax = plt.subplots(figsize=(6,6), dpi=150, facecolor="none")
    ax.imshow(rgba_img, extent=(df_m["lon"].min(), df_m["lon"].max(),
                                df_m["lat"].min(), df_m["lat"].max()),
          origin="lower", interpolation="bilinear")
    ax.axis("off")
    ax.set_facecolor("none")

    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=True)
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()

    return b64, float(df_m["lat"].min()), float(df_m["lat"].max()), float(df_m["lon"].min()), float(df_m["lon"].max()), vmin, vmax
# --------------------------------------------------
# STREAMLIT UI 
# --------------------------------------------------
if "future_df" not in st.session_state:
    st.session_state.future_df = None
if "month_choice" not in st.session_state:
    st.session_state.month_choice = None
if "map_key" not in st.session_state:
    st.session_state.map_key = "initial_map"

user_year = st.number_input("Enter prediction year", min_value=2025, max_value=2035, value=2025)
month_choice = st.selectbox("Select month to predict", list(range(1,13)), index=0)

if st.button(" Generate Prediction & Heatmap"):
    with st.spinner("Running LSTM → CNN model..."):
        st.session_state.future_df = predict_future_lst(user_year, [month_choice])
        st.session_state.month_choice = month_choice
        st.session_state.map_key = f"heatmap_{user_year}_{month_choice}"
        st.success(f" Prediction ready for {user_year}, Month {month_choice}")

# --------------------------------------------------
# SHOW MAP AND RESULTS (with interactive click)
# --------------------------------------------------
if st.session_state.future_df is not None:
    future_df = st.session_state.future_df
    month_choice = st.session_state.month_choice

    # ✅ Initialize session state list safely
    if "clicked_points" not in st.session_state:
        st.session_state.clicked_points = []

    st.dataframe(future_df.head())

    st.subheader(f" Month {month_choice} — Predicted LST Heatmap")
    b64, min_lat, max_lat, min_lon, max_lon, vmin, vmax = generate_heatmap(future_df, month_choice)

    # Create Base Map
    m = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="CartoDB dark_matter")

    # Overlay predicted heatmap
    ImageOverlay(
        image=f"data:image/png;base64,{b64}",
        bounds=[[min_lat, min_lon], [max_lat, max_lon]],
        opacity=0.65,
        interactive=False,
        cross_origin=False
    ).add_to(m)

    # Add previously clicked points as markers 
    for pt in st.session_state.clicked_points:
        # Reverted to minimal popup content as requested
        folium.Marker(
            [pt["lat"], pt["lon"]],
            popup=(
                f"<b>Latitude:</b> {pt['lat']:.4f}<br>"
                f"<b>Longitude:</b> {pt['lon']:.4f}<br>"
                f"<b>Predicted LST:</b> {pt['lst']:.2f} °C"
            ),
            icon=folium.Icon(color="red", icon="info-sign")
        ).add_to(m)

    # Render map and capture new click
    map_output = st_folium(m,height=600, key=st.session_state.map_key,use_container_width=True)

    
    # --------------------------------------------------
    # COLORBAR
    # --------------------------------------------------
    colormap = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap="turbo")
    fig, ax = plt.subplots(figsize=(3.5, 0.08), facecolor="none")
    cb = plt.colorbar(colormap, cax=ax, orientation="horizontal")
    cb.set_label("Predicted LST (°C)", fontsize=6, color="white", labelpad=1)
    cb.ax.tick_params(labelsize=6, colors="white", length=0.8, pad=2)
    cb.outline.set_edgecolor("white")
    cb.outline.set_linewidth(0.5)
    st.pyplot(fig, transparent=True, use_container_width=True)

    # --------------------------------------------------

    # --------------------------------------------------
    # HANDLE NEW MAP CLICK 
    # --------------------------------------------------
    

    if map_output and map_output.get("last_clicked"):
        clicked_lat = map_output["last_clicked"]["lat"]
        clicked_lon = map_output["last_clicked"]["lng"]

        MIN_LAT, MAX_LAT = 12.83779883, 13.13860009
        MIN_LON, MAX_LON = 77.46253613, 77.78357982

        if not (MIN_LAT <= clicked_lat <= MAX_LAT and MIN_LON <= clicked_lon <= MAX_LON):
            st.error(f"⚠️ Location out of bounds! This model only predicts LST for the Bengaluru region (Lat: {MIN_LAT}°-{MAX_LAT}°, Lon: {MIN_LON}°-{MAX_LON}°).")
            # Reset on error
            st.session_state.clicked_points = []

        else:
            

            # Find nearest grid point
            df_m = future_df[future_df["month"] == month_choice].copy()
            df_m["dist"] = np.sqrt((df_m["lat"] - clicked_lat) ** 2 + (df_m["lon"] - clicked_lon) ** 2)
            nearest_point = df_m.loc[df_m["dist"].idxmin()]

            local_avg_lst = df_m["Predicted_LST"].mean()
        
            uhi_score = nearest_point["Predicted_LST"] - local_avg_lst

            # Determine recommendation based on UHI Severity Score
            if uhi_score >= 0.7:
                severity_text = "Urgent Action Required (Severe Hotspot)"
            elif uhi_score >= 0.3:
                severity_text = "Moderate Action Recommended (Local Hotspot)"
            else:
                severity_text = "Heat is Well-Managed (Low UHI Impact)"

            # Find land use type
            landuse_type = get_nearest_landuse_type(clicked_lat, clicked_lon, landuse_df)


            # Get mitigation strategies 
            mitigation = suggest_mitigation(nearest_point, landuse_type)

            # Try to get place name using reverse geocoding
            geolocator = Nominatim(user_agent="uhi_dashboard")
            try:
                location = geolocator.reverse((clicked_lat, clicked_lon), language="en")
                place_name = location.address if location else "Unknown location"
                
            except:
                place_name = "Unknown location"

            # Overwrite session state (Reverted to single point logic)
            st.session_state.clicked_points=[{
                "lat": clicked_lat,
                "lon": clicked_lon,
                "lst": nearest_point["Predicted_LST"],
                "mitigation": mitigation,
                "place": place_name,
                "local_avg_lst": local_avg_lst,
                "uhi_score": uhi_score, 
                "severity_text": severity_text,
                "landuse_type": landuse_type
            }]

    # --------------------------------------------------
    # DISPLAY CLICKED POINTS & MITIGATION BELOW MAP
    # --------------------------------------------------
    if st.session_state.clicked_points:
        
        # Always take the first (and only) point in the list
        pt = st.session_state.clicked_points[0]

    
        # Format the mitigation list for display
        mitigation_list_html = "<ul>" + "".join([f"<li>{s}</li>" for s in pt["mitigation"]]) + "</ul>"
        
        # Use st.expander for a clean, collapsible "popup"
        with st.expander(
            f"📍 **Analysis for: {pt.get('place')}** | LST: {pt['lst']:.2f} °C | Land Use: {pt.get('landuse_type', 'N/A').replace('_default', '').title()}",
            expanded=True # Open by default
        ):
            # 1. Metrics Comparison (using st.columns)
            st.markdown("###  Urban Heat Island Analysis")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(label="Predicted LST (Click)", value=f"{pt['lst']:.2f} °C")
                
            with col2:
                st.metric(label="Local Area Avg LST", value=f"{pt['local_avg_lst']:.2f} °C")
                
            with col3:
                # Highlight the UHI severity score
                st.metric(
                    label="UHI Severity Score", 
                    value=f"{pt['uhi_score']:.2f} °C", 
                    delta=f"{pt['uhi_score']:.2f} °C (vs. Avg)"
                )
                
            st.divider()

            # 2. Actionable Recommendation
            st.markdown(f"###  Recommendation: {pt['severity_text']}")
            
            # 3. Detailed Strategies
            st.markdown("### Detailed Mitigation Strategies (LST/Index + Land Use based):")
            st.markdown(mitigation_list_html, unsafe_allow_html=True)
        # --------------------------------------------------
    # 4. AI Chatbot Response Section
    # --------------------------------------------------
    st.divider()
    st.markdown("### Smart Urban Assistant:")

    chatbot_message = (
        f"Hello! Based on my analysis for **{pt.get('place', 'this area')}**, "
        f"the predicted Land Surface Temperature is **{pt['lst']:.2f}°C**, "
        f"and the Urban Heat Island impact is **{pt['severity_text']}**.\n\n"
        f"Here’s what I recommend:\n"
        + "\n".join([f"- {s}" for s in pt['mitigation']])
    )

    st.chat_message("assistant").markdown(chatbot_message)

    # Optional voice output
    from gtts import gTTS
    import tempfile

    speech_text = (
        f"Based on the Urban Heat Island analysis for {pt.get('place', 'this area')}, "
        f"the temperature is {pt['lst']:.1f} degrees Celsius. "
        f"The UHI severity is: {pt['severity_text']}. "
        f"I recommend the following actions. "
        + " ".join(pt['mitigation'])
    )

    tts = gTTS(text=speech_text, lang='en')
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tts.save(tmp.name)
        st.audio(tmp.name, format="audio/mp3", autoplay=True)


    # DOWNLOAD PREDICTED DATA
    # --------------------------------------------------
    csv = future_df.to_csv(index=False).encode("utf-8")
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.download_button(
            label="Download Predicted Dataset",
            data=csv,
            file_name=f"Predicted_LST_{user_year}_Month_{month_choice}.csv",
            mime="text/csv"
        )