"""Mammal Explorer — importable Streamlit page, with embedded park photos.

Install: python -m pip install "streamlit>=1.45,<2" pandas numpy plotly requests pillow
Standalone: python -m streamlit run mammal_page.py
Group app: from mammal_page import render_mammal_page
           render_mammal_page()
For st.navigation: st.Page(render_mammal_page, title="Mammal Explorer")
Optional shared inputs: render_mammal_page(parks_csv=parks_df, wildlife_csv=wildlife_df)
Or pass data_dir=Path("data") for the original two CSV files.
Do not copy the embedded image strings into the main application.
"""
from __future__ import annotations

from io import BytesIO
from html import escape
from pathlib import Path
import re
import math
import base64
import wave
from PIL import Image

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


# Original park photographs, embedded as data URLs by park code.
from website_source import original_photos
PHOTO_MAP = original_photos()

# ===== Part 1: Data loading, cleaning, and helpers =====


DATA_BASE = "https://raw.githubusercontent.com/kirkwood-justin/park-atlas-data/main/"
PARK_FILE = "parks.csv"
MAMMAL_FILE = "wildlife_checklist_counts.csv"
REQUIRED_PARK = {"park_code", "name", "states", "visitors_2025"}
REQUIRED_MAMMAL = {"park_code", "mammal_species"}


class InvalidDatasetError(ValueError):
    """Raised when the uploaded files do not match the original data schema."""


def fetch_source_files(timeout: int = 22) -> tuple[bytes, bytes]:
    """Fetch the two ORIGINAL Park Atlas CSV files; no artificial data fallback."""
    output = []
    for filename in (PARK_FILE, MAMMAL_FILE):
        response = requests.get(DATA_BASE + filename, timeout=timeout)
        response.raise_for_status()
        output.append(response.content)
    return output[0], output[1]


def read_source_files(folder: Path) -> tuple[bytes, bytes] | None:
    """Use local CSVs when available; helpful in offline classes and presentations."""
    p, w = folder / PARK_FILE, folder / MAMMAL_FILE
    return (p.read_bytes(), w.read_bytes()) if p.is_file() and w.is_file() else None


def _csv(raw: bytes | str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(raw, pd.DataFrame):
        return raw.copy()
    if isinstance(raw, bytes):
        return pd.read_csv(BytesIO(raw), low_memory=False)
    return pd.read_csv(raw, low_memory=False)


def _states(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return "Unknown"
    return ", ".join(v.strip() for v in re.split(r"[|,;]+", str(value)) if v.strip())


def _state_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def prepare_data(
    parks_csv: bytes | str | Path | pd.DataFrame,
    wildlife_csv: bytes | str | Path | pd.DataFrame,
) -> pd.DataFrame:
    """Recreate the original HTML's code-based parks ↔ mammal counts join.

    Keep one row per park with a nonnegative, recorded mammal count. Missing
    visitation remains NaN instead of being silently changed to zero.
    """
    parks, wild = _csv(parks_csv), _csv(wildlife_csv)
    for frame in (parks, wild):
        frame.columns = frame.columns.astype(str).str.strip().str.lstrip("\ufeff")
    missing_parks = REQUIRED_PARK - set(parks.columns)
    missing_wild = REQUIRED_MAMMAL - set(wild.columns)
    if missing_parks or missing_wild:
        raise InvalidDatasetError(
            f"Wrong CSV files. Missing park columns: {sorted(missing_parks)}; "
            f"missing wildlife columns: {sorted(missing_wild)}. "
            "Please use parks.csv and wildlife_checklist_counts.csv."
        )
    for frame in (parks, wild):
        frame["park_code"] = frame["park_code"].fillna("").astype(str).str.strip().str.lower()
        frame.drop_duplicates("park_code", keep="first", inplace=True)
    wild["mammal_species"] = pd.to_numeric(wild["mammal_species"], errors="coerce")
    wild = wild[(wild["mammal_species"].notna()) & (wild["mammal_species"] >= 0)]
    joined = parks.merge(
        wild[["park_code", "mammal_species"]],
        on="park_code", how="inner", validate="one_to_one"
    )
    joined = joined[joined["park_code"].ne("")].copy()
    if joined.empty:
        raise InvalidDatasetError("No parks with recorded mammal counts were found.")
    joined["name"] = joined["name"].fillna("Unnamed place").astype(str)
    joined["states"] = joined["states"].map(_states)
    if "unit_type" in joined.columns:
        joined["unit_type"] = joined["unit_type"].fillna("").astype(str)
    elif "designation" in joined.columns:
        joined["unit_type"] = joined["designation"].fillna("").astype(str)
    else:
        joined["unit_type"] = "Park Unit"
    joined.loc[joined["unit_type"].str.strip().eq(""), "unit_type"] = "Park Unit"
    joined["visitors_2025"] = pd.to_numeric(joined["visitors_2025"], errors="coerce")
    joined.loc[joined["visitors_2025"] < 0, "visitors_2025"] = float("nan")
    joined["mammal_species"] = joined["mammal_species"].astype(int)
    keep = ["park_code", "name", "states", "unit_type", "mammal_species", "visitors_2025"]
    return joined[keep].sort_values(["mammal_species", "name"], ascending=[False, True]).reset_index(drop=True)


def available_states(data: pd.DataFrame) -> list[str]:
    """Split multi-state parks, just as the original UI did."""
    return sorted({state for value in data["states"] for state in _state_list(value) if state != "Unknown"})


def filter_parks(data: pd.DataFrame, state: str = "All states", min_mammals: int = 0) -> pd.DataFrame:
    if state not in ("All", "All states"):
        data = data[data["states"].map(lambda s: state in _state_list(s))]
    return data[data["mammal_species"] >= min_mammals].sort_values(
        ["mammal_species", "name"], ascending=[False, True]
    ).reset_index(drop=True)


def summary_numbers(data: pd.DataFrame) -> dict[str, float | int | None]:
    if data.empty:
        return {"matching": 0, "maximum": None, "median": None, "over50": 0}
    return {
        "matching": len(data),
        "maximum": int(data["mammal_species"].max()),
        "median": float(data["mammal_species"].median()),
        "over50": int((data["mammal_species"] >= 50).sum()),
    }


def distribution_points(data: pd.DataFrame, columns: int = 32) -> pd.DataFrame:
    """Return square-grid coordinates: each square represents ONE park."""
    if data.empty:
        return pd.DataFrame(columns=["park_code", "name", "states", "unit_type", "mammal_species", "visitors_2025", "bin", "x", "y"])
    result = []
    y_cursor = 0
    grouped = data.assign(bin=(data["mammal_species"] // 10) * 10).groupby("bin", sort=True)
    for bin_start, group in grouped:
        group = group.sort_values(["mammal_species", "name"]).reset_index(drop=True)
        for i, row in group.iterrows():
            point = row.to_dict()
            point.update(bin=int(bin_start), x=int(i % columns), y=-(y_cursor + i // columns))
            result.append(point)
        y_cursor += (len(group) - 1) // columns + 2
    return pd.DataFrame(result)


def displayed_data(data: pd.DataFrame, sort: str = "Mammal species") -> pd.DataFrame:
    if sort == "2025 visits":
        df = data.sort_values(["visitors_2025", "mammal_species"], ascending=[False, False], na_position="last")
    elif sort == "Place name":
        df = data.sort_values("name")
    else:
        df = data.sort_values(["mammal_species", "name"], ascending=[False, True])
    return df.reset_index(drop=True)


def export_csv(data: pd.DataFrame) -> bytes:
    df = data.rename(columns={
        "name": "Place", "states": "State", "unit_type": "Unit type",
        "mammal_species": "Mammal species", "visitors_2025": "2025 visits",
    })
    return df[["Place", "State", "Unit type", "Mammal species", "2025 visits"]].to_csv(index=False).encode("utf-8-sig")


# ===== Part 2: Plotly interactive charts =====

DARK = "#28322a"
GREEN = "#677a6b"
RUST = "#99562f"
GRID = "#e4e2db"
PAPER = "#faf9f6"


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(family="Arial, sans-serif", color=DARK, size=13),
        height=height, margin=dict(l=8, r=8, t=15, b=32),
        hoverlabel=dict(bgcolor=DARK, font_color="white", font_size=12),
        showlegend=False, dragmode="select", selectdirection="h",
    )
    return fig


def ranking_chart(data: pd.DataFrame, selected_code: str | None = None, axis_max=None) -> go.Figure:
    # Images are drawn in data coordinates, so the bar length still represents the count.
    top = data.head(10).copy()
    codes = top["park_code"].tolist()
    ys = list(range(len(top)))
    maximum = axis_max or max(5, math.ceil(float(data["mammal_species"].max()) / 5) * 5)
    fig = go.Figure()
    fills, outlines, widths = [], [], []
    for y, row in enumerate(top.itertuples()):
        photo = PHOTO_MAP.get(row.park_code)
        if photo and row.mammal_species > 0:
            # The image is cropped, never stretched, to a horizontal strip.
            raw = base64.b64decode(photo.split(",", 1)[1])
            with Image.open(BytesIO(raw)) as im:
                im = im.convert("RGB")
                ratio = max(0.2, (row.mammal_species / maximum) * 850 / 43)
                w, h = im.size
                if w / h > ratio:
                    nw = max(1, round(h * ratio)); left = (w - nw) // 2
                    im = im.crop((left, 0, left + nw, h))
                else:
                    nh = max(1, round(w / ratio)); upper = round((h - nh) * .53)
                    im = im.crop((0, upper, w, upper + nh))
                buffer = BytesIO(); im.save(buffer, format="JPEG", quality=87)
                image = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
            fig.add_layout_image(dict(source=image, xref="x", yref="y", x=0, y=y,
                sizex=row.mammal_species, sizey=.78, xanchor="left", yanchor="middle",
                sizing="stretch", layer="below", opacity=1))
        fills.append("rgba(0,0,0,0.001)" if photo else "#535b52")
        outlines.append(RUST if row.park_code == selected_code else "#555c55")
        widths.append(3 if row.park_code == selected_code else 1)
    # Transparent bars provide a real hover/click target over each photograph.
    fig.add_trace(go.Bar(x=top["mammal_species"], y=ys, orientation="h", width=.78,
        marker=dict(color=fills, line=dict(color=outlines, width=widths)),
        customdata=top[["park_code", "name", "states", "unit_type", "visitors_2025"]].to_numpy(),
        text=top["mammal_species"], textposition="outside", cliponaxis=False,
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[2]} · %{customdata[3]}<br>%{x} mammal species<br>%{customdata[4]:,.0f} annual visits<extra></extra>"))
    fig = _style(fig, height=max(150, 57 * len(top) + 55))
    fig.update_layout(margin=dict(l=5, r=45, t=5, b=42), dragmode="select", clickmode="event+select")
    fig.update_xaxes(title="Recorded mammal species · Top 10 matching places", range=[0, maximum * 1.04],
        tickvals=[maximum*i/5 for i in range(6)], showgrid=True, gridcolor=GRID, fixedrange=True)
    fig.update_yaxes(title=None, tickmode="array", tickvals=ys, ticktext=top["name"].tolist(),
        range=[len(top)-.5,-.5], automargin=True, tickfont_size=12, fixedrange=True)
    return fig


def distribution_chart(data: pd.DataFrame, selected_code: str | None = None) -> go.Figure:
    pts = distribution_points(data)
    fig = go.Figure()
    if pts.empty:
        return _style(fig, 350)
    labels = []
    ticks = []
    for bin_start, block in pts.groupby("bin", sort=True):
        ticks.append(float(block["y"].mean()))
        labels.append(f"{int(bin_start)}–{int(bin_start)+9} species ({len(block)})")
    colors = [RUST if code == selected_code else GREEN for code in pts["park_code"]]
    sizes = [23 if code == selected_code else 21 for code in pts["park_code"]]
    borders = [2.5 if code == selected_code else 0.6 for code in pts["park_code"]]
    fig.add_trace(go.Scatter(
        x=pts["x"], y=pts["y"], mode="markers", marker=dict(
            symbol="square", size=sizes, color=colors, line=dict(color=DARK, width=borders), opacity=0.86,
        ),
        customdata=pts[["park_code", "name", "states", "mammal_species"]].to_numpy(),
        hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[2]}<br>%{customdata[3]} species<extra></extra>",
    ))
    span = float(pts["y"].max() - pts["y"].min())
    fig = _style(fig, height=int(min(920, max(330, 65 + 29 * span))))
    fig.update_layout(dragmode="select", margin=dict(l=10, r=4, t=8, b=12))
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title=None, range=[-1, 32])
    fig.update_yaxes(tickvals=ticks, ticktext=labels, showgrid=False, zeroline=False, title=None, automargin=True)
    return fig


def visits_chart(data: pd.DataFrame, selected_code: str | None = None) -> go.Figure:
    df = data.dropna(subset=["visitors_2025"]).copy()
    df = df[df["visitors_2025"] >= 0]
    fig = go.Figure()
    if df.empty:
        return _style(fig, 370)
    df["log_visits"] = np.log10(df["visitors_2025"] + 1)
    colors = [RUST if code == selected_code else GREEN for code in df["park_code"]]
    sizes = [13 if code == selected_code else 8 for code in df["park_code"]]
    line_widths = [2 if code == selected_code else 0.6 for code in df["park_code"]]
    fig.add_trace(go.Scatter(
        x=df["log_visits"], y=df["mammal_species"], mode="markers",
        marker=dict(color=colors, size=sizes, opacity=0.75, line=dict(color=DARK, width=line_widths)),
        customdata=df[["park_code", "name", "states", "visitors_2025"]].to_numpy(),
        hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[2]}<br>%{y} species<br>%{customdata[3]:,.0f} visits (2025)<extra></extra>",
    ))
    fig = _style(fig, height=430)
    maximum = max(1.0, float(df["log_visits"].max()))
    minimum = max(0, math.floor(float(df["log_visits"].min())))
    tick_values = list(range(minimum, math.ceil(maximum) + 1))
    tick_text = ["0", "9", "99", "999", "9,999", "99.9k", "999k", "9.99M", "99.9M"]
    fig.update_xaxes(
        title="Recreation visits in 2025 (log scale: visits + 1)",
        range=[minimum, max(minimum+1, math.ceil(maximum))], tickmode="array", tickvals=tick_values,
        ticktext=[tick_text[t] if t < len(tick_text) else f"10^{t} − 1" for t in tick_values],
        showgrid=True, gridcolor=GRID, zeroline=False,
    )
    fig.update_yaxes(title="Recorded mammal species", showgrid=True, gridcolor=GRID, rangemode="tozero")
    fig.update_layout(dragmode="pan", clickmode="event+select", margin=dict(l=8, r=5, t=12, b=38))
    return fig


# ===== Part 3: Streamlit application =====




@st.cache_data(ttl=12*3600, show_spinner=False)
def get_remote_files() -> tuple[bytes, bytes]:
    return fetch_source_files()

@st.cache_data(show_spinner=False)
def clean_files(parks_bytes: bytes, mammal_bytes: bytes) -> pd.DataFrame:
    return prepare_data(parks_bytes, mammal_bytes)


def selected_from_event(event, displayed_codes: list[str]) -> str | None:
    """Get a selected park code from native Plotly/Streamlit selection events."""
    try:
        pts = event["selection"]["points"]
        if not pts:
            return None
        p = pts[-1]
        code = p.get("customdata", [])
        if isinstance(code, (list, tuple)) and len(code):
            return str(code[0])
        i = p.get("point_index", p.get("point_number"))
        if isinstance(i, int) and 0 <= i < len(displayed_codes):
            return displayed_codes[i]
    except (KeyError, TypeError, IndexError):
        return None
    return None


def chart_selected(key):
    event = st.session_state.get(key, {})
    code = selected_from_event(event, [])
    if code:
        st.session_state["mammal_selected_code"] = code
        st.session_state["mammal_sound_pending"] = True


def table_selected(sorted_view):
    rows = st.session_state.get("mammal_park_table", {}).get("selection", {}).get("rows", [])
    if rows and rows[0] < len(sorted_view):
        st.session_state["mammal_selected_code"] = str(sorted_view.iloc[rows[0]]["park_code"])
        st.session_state["mammal_sound_pending"] = True


def tone_bytes(count):
    # Same pitch mapping as the original: 180 + 7 * species count.
    rate = 22050
    t = np.arange(int(rate * .25)) / rate
    envelope = np.minimum(t / .025, 1) * np.exp(-12 * t)
    samples = (np.sin(2 * np.pi * (180 + 7 * count) * t) * envelope * 2600).astype("<i2")
    buf = BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate); out.writeframes(samples.tobytes())
    return buf.getvalue()


def reset_filters() -> None:
    """Widget callbacks execute before the next Streamlit render."""
    st.session_state["mammal_state_select"] = "All states"
    st.session_state["mammal_min_species"] = 0
    st.session_state["mammal_selected_code"] = None


def format_count(x: object) -> str:
    if pd.isna(x):
        return "Not available"
    return f"{int(x):,}"



def render_mammal_page(parks_csv=None, wildlife_csv=None, data_dir=None):
    """Render only the mammal page; the group app owns navigation and page config."""
    with st.container(key="mammal_page"):
        st.markdown("""
        <style>
          .st-key-mammal_page {background:#faf9f6;color:#20221f;padding: 0 12px;}
          .st-key-mammal_page h1, .st-key-mammal_page h2, .st-key-mammal_page h3 {font-family:Georgia,'Times New Roman',serif!important;font-weight:400!important;}
          .st-key-mammal_page h1 {font-size:2.5rem!important;}
          .st-key-mammal_page h2 {font-size:1.75rem!important;}
          .st-key-mammal_page div[data-testid='stMetricValue'] {font-family:Georgia,'Times New Roman',serif;font-weight:400;}
          .st-key-mammal_page div[data-testid='stMetric'] {border-top:1px solid #d9d7ce;padding:9px 0;}
          .st-key-mammal_page a {color:#5a593f;}
          .st-key-mammal_page .mammal-top {text-align:right;font-size:0.82rem;letter-spacing:.08em;border-bottom:1px solid #36362e;padding-bottom:13px;color:#4d514b;}
          .st-key-mammal_page .eyebrow {font-size:0.72rem;color:#98502c;letter-spacing:.14em;text-transform:uppercase;font-weight:700;}
          .st-key-mammal_page .hero-sub {font:1.26rem Georgia,'Times New Roman',serif;margin-top:.2rem;}
          .st-key-mammal_page .muted {color:#5d605a;font-size:.89rem;}
          .st-key-mammal_page .line {border-top:1px solid #363a33;margin:28px 0 16px;}
          .st-key-mammal_page .step {border-top:1px solid #ddd9d2;padding-top:10px;font-size:0.86rem;}
          .st-key-mammal_page .step b {font-size:0.73rem;letter-spacing:.10em;color:#98502c;}
          .st-key-mammal_page .step p {margin:.15rem 0;color:#565c57;}
          .st-key-mammal_page .note {background:#f0ede6;border-left:3px solid #98502c;padding:11px 16px;margin:13px 0;font-size:0.90rem;}
          .st-key-mammal_page .closing {background:#eae5db;padding:20px 22px;margin:24px 0 14px;}
          .st-key-mammal_page .closing h3 {margin-top:0;}
          .st-key-mammal_page .selected-detail {border-top:1px solid #ccc7bc;border-bottom:1px solid #ccc7bc;padding:12px 4px;margin:12px 0;}
          .st-key-mammal_page .stButton>button {border-radius:1px!important;}
          .st-key-mammal_page .st-key-mammal_sound_output {height:0!important; min-height:0!important; overflow:hidden;}
          .st-key-mammal_page div[data-testid='stDataFrame'] {border:1px solid #e2dfd7;}
        </style>
        """, unsafe_allow_html=True)
        st.markdown('<div class="mammal-top"><a href="#mammal-explorer">Mammals</a> &nbsp;&nbsp; <a href="#mammal-full-data">Data</a> &nbsp;&nbsp; <a href="#mammal-sources">Sources</a></div>', unsafe_allow_html=True)
        hero, aside = st.columns([1.55, 1], gap="large", vertical_alignment="center")
        with hero:
            st.markdown('<div class="eyebrow">MAMMALS</div>', unsafe_allow_html=True)
            st.title("Mammal Explorer", anchor="mammal-explorer")
            st.markdown('<div class="hero-sub">Mammal species across the National Park System</div>', unsafe_allow_html=True)
            st.write("Our goal is to help wildlife lovers find a suitable destination without searching for each park one by one.")
            st.caption("A checklist counts different species, not individual animals.")
        with aside:
            st.markdown('<div class="eyebrow">RESEARCH FOCUS</div>', unsafe_allow_html=True)
            st.markdown('### Mammal diversity and park popularity')
            st.write("We compare species counts, explore their distribution, and look at annual visits to find suitable places.")

        s1, s2, s3, s4 = st.columns(4, gap="small")
        for col, label, title, desc in zip(
            (s1, s2, s3, s4),
            ("01 / COMPARE", "02 / UNDERSTAND", "03 / DISCOVER", "04 / CHOOSE"),
            ("See the largest checklists", "Explore the distribution", "Look beyond popularity", "Find matching places"),
            ("Compare species counts.", "See what is common.", "Compare species and visits.", "Find places that fit your interests."),
        ):
            with col:
                st.markdown(f'<div class="step"><b>{label}</b><br>{title}<p>{desc}</p></div>', unsafe_allow_html=True)

        if parks_csv is not None or wildlife_csv is not None:
            if parks_csv is None or wildlife_csv is None:
                st.error("Both shared Park Atlas data sources are required.")
                return
            try:
                all_parks = prepare_data(parks_csv, wildlife_csv)
                source_note = "Shared Park Atlas data"
            except Exception as exc:
                st.error(f"Could not load the shared park data: {exc}")
                return
        else:
            # Support internet-based automatic loading, local same-folder CSVs, and manual uploads.
            with st.expander("Data source / upload CSV files", expanded=False):
                source_mode = st.radio(
                    "Load the original Park Atlas data",
                    ["Automatic (local files or GitHub)", "Upload my two CSV files"],
                    horizontal=True, key="mammal_source_mode",
                    help="The two files must be parks.csv and wildlife_checklist_counts.csv."
                )
                up_parks = up_mammals = None
                if source_mode == "Upload my two CSV files":
                    u1, u2 = st.columns(2)
                    with u1:
                        up_parks = st.file_uploader("parks.csv", type="csv", key="mammal_up_parks")
                    with u2:
                        up_mammals = st.file_uploader("wildlife_checklist_counts.csv", type="csv", key="mammal_up_mammals")

            try:
                if source_mode == "Upload my two CSV files":
                    if up_parks is None or up_mammals is None:
                        st.info("Upload both original CSV files to load the dashboard.")
                        return
                    park_bytes, mammal_bytes = up_parks.getvalue(), up_mammals.getvalue()
                    source_note = "Uploaded Park Atlas CSV files"
                else:
                    local = read_source_files(Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent)
                    if local:
                        park_bytes, mammal_bytes = local
                        source_note = "Local Park Atlas CSV files"
                    else:
                        with st.spinner("Loading Park Atlas data..."):
                            park_bytes, mammal_bytes = get_remote_files()
                        source_note = "Park Atlas GitHub CSV files"
                all_parks = clean_files(park_bytes, mammal_bytes)
            except Exception as exc:
                st.error(f"Could not load the park data: {exc}")
                st.info("To work offline, put parks.csv and wildlife_checklist_counts.csv beside app.py, or select Upload my two CSV files above.")
                return

        st.markdown('<div class="line"></div><div class="eyebrow">FILTER AND EXPLORE</div>', unsafe_allow_html=True)
        st.header("Explore by interest")
        st.caption("Users can filter the data by state or minimum mammal species. All charts use the same selection, so users can narrow down their choices.")
        state_options = ["All states"] + available_states(all_parks)
        max_mammals = int(all_parks["mammal_species"].max())
        if st.session_state.get("mammal_state_select", "All states") not in state_options:
            st.session_state["mammal_state_select"] = "All states"
        if st.session_state.get("mammal_min_species", 0) > max_mammals:
            st.session_state["mammal_min_species"] = 0
        state_col, minimum_col, reset_col = st.columns([1.1, 1.7, .5], vertical_alignment="bottom")
        with state_col:
            state = st.selectbox("State or territory", state_options, key="mammal_state_select")
        with minimum_col:
            max_mammals = int(all_parks["mammal_species"].max())
            minimum = st.slider("Minimum mammal species", min_value=0, max_value=max(1, max_mammals), value=0, key="mammal_min_species")
        with reset_col:
            st.button("Reset filters", key="mammal_reset", use_container_width=True, on_click=reset_filters)

        view = filter_parks(all_parks, state, minimum)
        stats = summary_numbers(view)
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Matching places", f"{stats['matching']:,}")
        with m2:
            st.metric("Most mammal species", "—" if stats["maximum"] is None else f"{stats['maximum']:,}")
        with m3:
            st.metric("Places with 50+ species", f"{stats['over50']:,}")

        if view.empty:
            st.info("No matching parks. Try a different state or lower the minimum species count.")
            return

        st.caption(f"{len(view)} matching places. The highest recorded count is {stats['maximum']} mammal species. "
                   f"{stats['over50']} places record at least 50 species.")
        if "mammal_selected_code" not in st.session_state:
            st.session_state["mammal_selected_code"] = None
        if st.session_state["mammal_selected_code"] not in set(view["park_code"]):
            st.session_state["mammal_selected_code"] = None

        st.markdown('<div class="line"></div><div class="eyebrow">01 / COMPARE DESTINATIONS</div>', unsafe_allow_html=True)
        st.header("Mammal species rankings")
        st.caption("The first chart shows the top 10 matching places. Bar length shows the species count, and real park photos help users identify different places. Users can hover for details or click to highlight the same place in all charts. Higher notes mean more mammal species.")
        top = view.head(10)
        st.plotly_chart(
            ranking_chart(view, st.session_state["mammal_selected_code"], max(5, math.ceil(max_mammals / 5) * 5)),
            key="mammal_top_ten_chart", on_select=lambda: chart_selected("mammal_top_ten_chart"),
            selection_mode="points", use_container_width=True, config={"displayModeBar": False},
        )

        if st.session_state["mammal_selected_code"]:
            row = view[view["park_code"] == st.session_state["mammal_selected_code"]].iloc[0]
            st.markdown('<div class="selected-detail"><div class="eyebrow">SELECTED PLACE</div></div>', unsafe_allow_html=True)
            d1, d2, d3 = st.columns([2, 1, 1])
            with d1:
                st.subheader(str(row["name"]))
                st.caption(f"{row['states']} · {row['unit_type']}")
            with d2:
                st.metric("Mammal species", format_count(row["mammal_species"]))
            with d3:
                st.metric("2025 visits", format_count(row["visitors_2025"]))
            if re.fullmatch(r"[a-z0-9]{4,12}", str(row["park_code"])):
                st.markdown(f"[Official National Park Service page](https://www.nps.gov/{row['park_code']}/index.htm)")
        else:
            st.caption("Select any bar, square, dot or table name to see details here.")

        st.markdown('<div class="note">The ranking only shows the top places. It does not show how common these species counts are.</div>', unsafe_allow_html=True)
        st.markdown('<div class="line"></div>', unsafe_allow_html=True)
        with st.container():
            st.markdown('<div class="eyebrow">02 / SPECIES DISTRIBUTION</div>', unsafe_allow_html=True)
            st.header("Distribution of mammal species counts")
            st.caption("Each square represents one place. The groups show how common different species counts are. Users can compare a selected place with all other matching places.")
            dist_event = st.plotly_chart(
                distribution_chart(view, st.session_state["mammal_selected_code"]),
                key="mammal_distribution_chart", on_select=lambda: chart_selected("mammal_distribution_chart"), selection_mode="points", use_container_width=True, config={"displayModeBar": False},
            )
            # Reuse the distribution_points function defined above.
            st.caption(f"Each square represents one of {len(view)} matching places.")
        with st.container():
            st.markdown('<div class="eyebrow">03 / WILDLIFE AND VISITS</div>', unsafe_allow_html=True)
            st.header("Mammal species and annual visits")
            st.caption("Each dot represents one place. We use a log scale (visits + 1) to separate places with fewer visits. Users can scroll to zoom in and drag the chart to explore different places.")
            scatter = st.plotly_chart(
                visits_chart(view, st.session_state["mammal_selected_code"]),
                key="mammal_visits_scatter_chart", on_select=lambda: chart_selected("mammal_visits_scatter_chart"), selection_mode="points", use_container_width=True, config={"displayModeBar": False, "scrollZoom": True},
            )
            valid_visits = view[view["visitors_2025"].notna() & (view["visitors_2025"] >= 0)]
            most_visited = view.dropna(subset=["visitors_2025"]).sort_values("visitors_2025", ascending=False)
            if not most_visited.empty:
                most_name = most_visited.iloc[0]["name"]
                st.caption(f"{view.iloc[0]['name']} has the largest checklist; {most_name} has the most 2025 visits."
                           + (" They are the same place." if most_name == view.iloc[0]["name"] else " They are different places."))
            else:
                st.caption("No visitor counts are available for this selection.")

        st.caption("A highlighted park uses a darker outline. Annual visits do not tell us how crowded a park is at a specific time.")
        st.markdown('<div class="line"></div><div class="eyebrow">04 / ALL MATCHING RECORDS</div>', unsafe_allow_html=True)
        st.header("Explore the full data", anchor="mammal-full-data")
        st.caption("Finally, users can explore the full data. They can sort all matching records by mammal species or annual visits to find places that fit their interests. Select a name to highlight it in the charts.")
        with st.expander(f"View all matching records ({len(view):,})", expanded=False):
            sorting, download_col = st.columns([2, 1])
            with sorting:
                sort_order = st.selectbox("Sort by", ["Mammal species", "2025 visits"], key="mammal_sort")
            sorted_view = displayed_data(view, sort_order)
            with download_col:
                st.download_button("Download filtered CSV", key="mammal_download", data=export_csv(sorted_view), file_name="mammals_filtered.csv", mime="text/csv", use_container_width=True)
            display = sorted_view.rename(columns={
                "name": "Place", "states": "State", "unit_type": "Unit type",
                "mammal_species": "Mammals", "visitors_2025": "2025 visits",
            })[["Place", "State", "Unit type", "Mammals", "2025 visits"]]
            table_event = st.dataframe(display, hide_index=True, use_container_width=True,
                                       on_select=lambda: table_selected(sorted_view), selection_mode="single-row", key="mammal_park_table")

        st.markdown(
            f'<div class="closing"><h3>Finding a wildlife destination</h3>'
            f'<p>{len(view)} places match the filters. <b>{escape(str(view.iloc[0]["name"]))}</b> has the most '
            f'recorded mammal species ({int(view.iloc[0]["mammal_species"])}), compared with a '
            f'median of {stats["median"]:g}.</p>'
            '<p>Overall, wildlife lovers can make a shortlist based on both mammal diversity and park popularity. However, species counts do not tell us when or where animals can be seen. Annual visits do not measure crowding at a specific time. The results are a starting point, not a promise of animal sightings.</p></div>', unsafe_allow_html=True
        )
        st.markdown('<div class="line"></div><div class="eyebrow">05 / ABOUT THE DATA</div>', unsafe_allow_html=True)
        st.header("Data notes and sources", anchor="mammal-sources")
        st.caption(f"{len(all_parks):,} parks and other NPS places have recorded mammal counts in the source data. Source: {source_note}.")
        st.write("Counts describe recorded mammal species, not individual animals or the likelihood of a sighting. "
                 "Check official park information before visiting.")
        st.markdown(
            "[Park Atlas dataset](https://github.com/kirkwood-justin/park-atlas-data) · "
            "[NPS wildlife information](https://www.nps.gov/subjects/wildlife/index.htm)"
        )

        # Play a short tone after a selection; browser autoplay policies may block it.
        if st.session_state.pop("mammal_sound_pending", False) and st.session_state.get("mammal_selected_code"):
            selected = view[view["park_code"] == st.session_state["mammal_selected_code"]]
            if not selected.empty:
                with st.container(key="mammal_sound_output"):
                    st.audio(tone_bytes(int(selected.iloc[0]["mammal_species"])), format="audio/wav", autoplay=True)
        st.markdown("[Back to top ↑](#mammal-explorer)")


if __name__ == "__main__":
    st.set_page_config(page_title="Mammal Explorer", layout="wide")
    render_mammal_page()
