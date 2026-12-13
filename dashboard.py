
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

# ==========================================
# YOLO VISION - TRAFFIC MANAGEMENT DASHBOARD
# ==========================================

st.set_page_config(
    page_title="YOLO VISION | Traffic Intelligence",
    page_icon="🚦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "data" / "tracking.csv"
VIDEO_PATH = BASE_DIR / "results" / "tracked_video_browser.mp4"
ORIGINAL_VIDEO_PATH = BASE_DIR / "results" / "traffic.mp4"


# ==========================================
# PROFESSIONAL DARK THEME
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

.stApp {
    background: radial-gradient(
        circle at 85% 0%,
        #172943 0%,
        #0B1220 48%
    );
    color: #E8EEF7;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101B2D,
        #0D1727
    );
    border-right: 1px solid #26364D;
}

[data-testid="stSidebar"] * {
    color: #DCE6F3;
}

.block-container {
    padding-top: 1.6rem;
    max-width: 1500px;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #F2F6FC !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #172943,
        #111C2F
    );
    border: 1px solid #2A3B53;
    padding: 16px 18px;
    border-radius: 15px;
}

[data-testid="stMetricLabel"] {
    color: #A9B8CC !important;
}

[data-testid="stMetricValue"] {
    color: #F5F8FC !important;
}

.hero {
    background: linear-gradient(
        110deg,
        rgba(40,199,217,.15),
        rgba(91,141,239,.12)
    );
    border: 1px solid #2B5267;
    padding: 23px 26px;
    border-radius: 18px;
    margin-bottom: 22px;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    color: #F4F8FD;
}

.hero-sub {
    color: #AABAD0;
    margin-top: 5px;
}

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #2D526A;
    background: #17334A;
    color: #EAF7FC;
    font-weight: 700;
}

hr {
    border-color: #26364D;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

@st.cache_data(show_spinner=False)
def read_csv(path, modified):
    return pd.read_csv(path)


def chart_style(fig, height=390):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#DCE6F3",
            size=13
        ),
        title_font=dict(
            family="Manrope",
            size=17,
            color="#F2F6FC"
        ),
        height=height,
        margin=dict(
            l=20,
            r=25,
            t=65,
            b=45
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            bgcolor="rgba(0,0,0,0)"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#33465F"
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,.15)",
        zeroline=False
    )

    return fig


def video_player(path, label):

    st.subheader(label)

    if not path.is_file():

        st.error(f"Video not found: {path}")
        return

    size = path.stat().st_size

    st.caption(
        f"{path.name} • {size/(1024*1024):.2f} MB"
    )

    if size == 0:

        st.error("Video file is empty. Run tracking.py again.")
        return

    st.video(
        path.read_bytes(),
        format="video/mp4"
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("## 🚦 YOLO VISION")

    st.caption(
        "INTELLIGENT TRAFFIC MANAGEMENT"
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Vehicle Registry",
            "Traffic Analytics",
            "Detection History",
            "Processed Video"
        ]
    )

    st.divider()

    if st.button(
        "↻ Refresh dashboard",
        use_container_width=True
    ):

        st.cache_data.clear()
        st.rerun()


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <div class="hero-title">
        Traffic Intelligence Dashboard
    </div>

    <div class="hero-sub">
        YOLO-powered vehicle detection,
        tracking and analytics
    </div>

</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRACKING DATA
# ==========================================

if not CSV_PATH.is_file():

    st.error(
        f"Tracking CSV not found: {CSV_PATH}"
    )

    st.info(
        "Run python tracking.py first, "
        "then refresh the dashboard."
    )

    st.stop()


try:

    df = read_csv(
        str(CSV_PATH),
        CSV_PATH.stat().st_mtime
    )

except Exception as e:

    st.error(
        f"Could not read tracking.csv: {e}"
    )

    st.stop()


# Expected columns

required = [
    "timestamp",
    "frame",
    "track_id",
    "asset_id",
    "asset_type",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2"
]


# Add missing columns if necessary

for col in required:

    if col not in df.columns:

        df[col] = pd.NA


# Data cleaning

df["asset_type"] = (
    df["asset_type"]
    .fillna("Unknown")
    .astype(str)
    .str.title()
)

df["asset_id"] = (
    df["asset_id"]
    .fillna("Unknown")
    .astype(str)
)

df["track_id"] = df["track_id"].astype("string")

df["confidence"] = pd.to_numeric(
    df["confidence"],
    errors="coerce"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)


# ==========================================
# SIDEBAR FILTERS
# ==========================================

with st.sidebar:

    types = sorted(
        df["asset_type"].unique().tolist()
    )

    chosen = st.multiselect(
        "Vehicle type filter",
        types,
        default=types
    )

    min_conf = st.slider(
        "Minimum confidence",
        0.0,
        1.0,
        0.0,
        0.05
    )


data = df[
    df["asset_type"].isin(chosen)
].copy()

if data["confidence"].notna().any():

    data = data[
        data["confidence"].isna()
        | (data["confidence"] >= min_conf)
    ]


# ==========================================
# CALCULATE DASHBOARD METRICS
# ==========================================

counts = (
    data.groupby("asset_type")
    .size()
    .reset_index(name="Detection records")
    .sort_values(
        "Detection records",
        ascending=False
    )
)

total = len(data)

assets = data.loc[
    data.asset_id != "Unknown",
    "asset_id"
].nunique()

tracks = data["track_id"].nunique()

avg_conf = data["confidence"].mean()


# ==========================================
# PAGE 1: DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.subheader("Operational Overview")

    a, b, c, d = st.columns(4)

    a.metric(
        "Detection records",
        f"{total:,}"
    )

    b.metric(
        "Unique asset labels",
        f"{assets:,}"
    )

    c.metric(
        "Unique tracker IDs",
        f"{tracks:,}"
    )

    d.metric(
        "Average confidence",
        f"{avg_conf:.1%}"
        if pd.notna(avg_conf)
        else "N/A"
    )

    left, right = st.columns([1.2, 1])

    # Vehicle bar chart

    with left:

        st.subheader(
            "Vehicle detections by type"
        )

        if not counts.empty:

            fig = px.bar(
                counts,
                x="asset_type",
                y="Detection records",
                color="asset_type",
                text="Detection records",

                color_discrete_sequence=[
                    "#28C7D9",
                    "#5B8DEF",
                    "#35C98A",
                    "#F5B84B",
                    "#A78BFA"
                ]
            )

            fig.update_traces(
                textposition="outside",
                cliponaxis=False,
                textfont=dict(
                    size=14,
                    color="#F4F8FC"
                )
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Vehicle category",
                yaxis_title="Detection records"
            )

            st.plotly_chart(
                chart_style(fig),
                use_container_width=True
            )

        else:

            st.info(
                "No records for the selected filters."
            )


    # Vehicle distribution

    with right:

        st.subheader("Vehicle mix")

        if not counts.empty:

            fig = px.pie(
                counts,
                names="asset_type",
                values="Detection records",
                hole=0.62,

                color_discrete_sequence=[
                    "#28C7D9",
                    "#5B8DEF",
                    "#35C98A",
                    "#F5B84B",
                    "#A78BFA"
                ]
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                chart_style(fig),
                use_container_width=True
            )

        else:

            st.info("No data available.")


    st.divider()

    st.subheader("Recent detections")

    recent = data.sort_values(
        "timestamp",
        ascending=False,
        na_position="last"
    ).head(12)

    st.dataframe(
        recent[required],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PAGE 2: VEHICLE REGISTRY
# ==========================================

elif page == "Vehicle Registry":

    st.subheader("Vehicle Registry")

    st.caption(
        "Asset labels are assigned during this processing run; "
        "they are not permanent real-world identities."
    )

    registry = (
        data.groupby(
            ["asset_id", "asset_type"],
            dropna=False
        )
        .agg(
            Detection_records=("asset_id", "size"),
            First_seen=("timestamp", "min"),
            Last_seen=("timestamp", "max"),
            Average_confidence=("confidence", "mean")
        )
        .reset_index()
        .sort_values(
            "Detection_records",
            ascending=False
        )
    )

    st.metric(
        "Registered asset labels",
        registry["asset_id"].nunique()
    )

    st.dataframe(
        registry,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download registry CSV",
        registry.to_csv(index=False).encode(),
        "vehicle_registry.csv",
        "text/csv"
    )


# ==========================================
# PAGE 3: TRAFFIC ANALYTICS
# ==========================================

elif page == "Traffic Analytics":

    st.subheader("Traffic Analytics")

    st.caption(
        "These charts summarize detection records. "
        "They do not directly measure road speed, "
        "traffic flow or congestion."
    )

    if counts.empty:

        st.info("No data available for the selected filters.")

    else:

        left, right = st.columns(2)

        # Horizontal bar chart

        with left:

            fig = px.bar(
                counts.sort_values(
                    "Detection records"
                ),

                x="Detection records",
                y="asset_type",

                orientation="h",
                color="asset_type",
                text="Detection records",

                title="Detection records by vehicle type",

                color_discrete_sequence=[
                    "#28C7D9",
                    "#5B8DEF",
                    "#35C98A",
                    "#F5B84B",
                    "#A78BFA"
                ]
            )

            fig.update_traces(
                textposition="outside",
                cliponaxis=False
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Number of records",
                yaxis_title=""
            )

            st.plotly_chart(
                chart_style(fig, 430),
                use_container_width=True
            )


        # Confidence analysis

        with right:

            conf = data.dropna(
                subset=["confidence"]
            )

            if not conf.empty:

                fig = px.box(
                    conf,
                    x="asset_type",
                    y="confidence",
                    color="asset_type",

                    title="Model confidence distribution",

                    color_discrete_sequence=[
                        "#28C7D9",
                        "#5B8DEF",
                        "#35C98A",
                        "#F5B84B",
                        "#A78BFA"
                    ]
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_title="Vehicle type",
                    yaxis_title="Confidence"
                )

                fig.update_yaxes(
                    range=[0, 1],
                    tickformat=".0%"
                )

                st.plotly_chart(
                    chart_style(fig, 430),
                    use_container_width=True
                )

            else:

                st.info(
                    "Confidence values are unavailable."
                )


        # Detection timeline

        timed = data.dropna(
            subset=["timestamp"]
        )

        if not timed.empty:

            timeline = (
                timed.set_index("timestamp")
                .resample("1min")
                .size()
                .reset_index(
                    name="Detection records"
                )
            )

            fig = px.line(
                timeline,
                x="timestamp",
                y="Detection records",
                markers=True,
                title="Detection records over processing time"
            )

            fig.update_traces(
                line=dict(
                    color="#28C7D9",
                    width=3
                ),
                marker=dict(size=7)
            )

            st.plotly_chart(
                chart_style(fig, 350),
                use_container_width=True
            )


# ==========================================
# PAGE 4: DETECTION HISTORY
# ==========================================

elif page == "Detection History":

    st.subheader("Detection History")

    query = st.text_input(
        "Search asset ID or tracker ID",
        placeholder="e.g. A001"
    )

    history = data.copy()

    if query.strip():

        q = query.strip().lower()

        history = history[
            history["asset_id"].str.lower().str.contains(
                q,
                na=False
            )
            |
            history["track_id"].str.lower().str.contains(
                q,
                na=False
            )
        ]

    history = history.sort_values(
        "timestamp",
        ascending=False,
        na_position="last"
    )

    st.caption(
        f"{len(history):,} records"
    )

    st.dataframe(
        history[required],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download detection history",
        history[required].to_csv(index=False).encode(),
        "detection_history.csv",
        "text/csv"
    )


# ==========================================
# PAGE 5: PROCESSED VIDEO
# ==========================================

elif page == "Processed Video":

    st.subheader("Processed Traffic Video")

    st.caption(
        "YOLO-annotated output generated by tracking.py."
    )

    video_player(
        VIDEO_PATH,
        "YOLO processed output"
    )

    with st.expander("View original input video"):

        video_player(
            ORIGINAL_VIDEO_PATH,
            "Original traffic video"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "YOLO VISION • Intelligent Traffic Management "
    "• Analytics are calculated from tracking.csv."
)
