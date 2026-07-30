import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import plotly.graph_objects as go
from tensorflow.keras.models import load_model


# =========================================================
# LOAD ARTIFACTS: SCALER + 3 MODEL
# =========================================================
def load_saved_artifacts():
    """Memuat scaler dan tiga model hasil training: ARIMA, LSTM, dan GRU."""
    paths = {
        "scaler_X": "saved_models/scaler_X.pkl",
        "scaler_y": "saved_models/scaler_y.pkl",
        "arima": "saved_models/model_arima.pkl",
        "lstm": "saved_models/model_lstm.keras",
        "gru": "saved_models/model_gru.keras",
    }

    missing_files = [path for path in paths.values() if not os.path.exists(path)]
    if missing_files:
        raise FileNotFoundError(
            "File model belum lengkap. File yang belum ada: " + ", ".join(missing_files)
        )

    scaler_X = joblib.load(paths["scaler_X"])
    scaler_y = joblib.load(paths["scaler_y"])
    model_arima = joblib.load(paths["arima"])
    model_lstm = load_model(paths["lstm"])
    model_gru = load_model(paths["gru"])
    return scaler_X, scaler_y, model_arima, model_lstm, model_gru


# =========================================================
# HISTORICAL DATA WINDOW
# =========================================================
def get_historical_data_3d(file_path, input_buka, input_tinggi, input_rendah):
    """Mengambil 29 data historis terakhir. Jika file tidak ditemukan, gunakan data simulasi."""
    if os.path.exists(file_path):
        try:
            df_raw = pd.read_excel(file_path)
            df_raw["Tanggal"] = pd.to_datetime(df_raw["Tanggal"])
            df_raw = df_raw.sort_values(by="Tanggal", ascending=True).reset_index(drop=True)

            for col in ["Buka", "Tinggi", "Rendah"]:
                df_raw[col] = (
                    df_raw[col]
                    .astype(str)
                    .str.replace("Rp", "", regex=False)
                    .str.replace(" ", "", regex=False)
                    .str.replace(",", "", regex=False)
                )
                df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

            df_clean = df_raw[["Buka", "Tinggi", "Rendah"]].dropna().tail(29).values
            if len(df_clean) == 29:
                return df_clean
        except Exception:
            pass

    # Fallback data sintetis jika dataset tidak tersedia
    np.random.seed(42)
    simulated_history = []
    for i in range(29):
        factor = 1.0 + (np.random.normal(0, 0.011) - 0.0004 * (29 - i))
        simulated_history.append([
            input_buka * factor,
            input_tinggi * factor,
            input_rendah * factor,
        ])
    return np.array(simulated_history)


# =========================================================
# PREDICTION FUNCTION
# =========================================================
def predict_all_models(model_arima, model_lstm, model_gru, scaler_y, final_input_tensor):
    """Melakukan prediksi satu langkah ke depan dari model ARIMA, LSTM, dan GRU."""
    arima_result = model_arima.forecast(steps=1)
    if hasattr(arima_result, "iloc"):
        pred_arima = float(arima_result.iloc[0])
    else:
        pred_arima = float(np.array(arima_result).flatten()[0])

    pred_lstm_scaled = model_lstm.predict(final_input_tensor, verbose=0)
    pred_lstm = float(scaler_y.inverse_transform(pred_lstm_scaled)[0][0])

    pred_gru_scaled = model_gru.predict(final_input_tensor, verbose=0)
    pred_gru = float(scaler_y.inverse_transform(pred_gru_scaled)[0][0])

    return pred_arima, pred_lstm, pred_gru


# =========================================================
# CHART FUNCTION: FINTECH STYLE
# =========================================================
def create_fintech_forecast_chart(full_window_30_days_X, pred_arima, pred_lstm, pred_gru):
    steps = list(range(1, 31))
    open_price = full_window_30_days_X[:, 0]
    high_price = full_window_30_days_X[:, 1]
    low_price = full_window_30_days_X[:, 2]

    forecast_data = {
        "ARIMA": {"x": 30.18, "y": pred_arima, "color": "#fb923c", "symbol": "circle"},
        "LSTM": {"x": 30.52, "y": pred_lstm, "color": "#facc15", "symbol": "diamond"},
        "GRU": {"x": 30.86, "y": pred_gru, "color": "#a78bfa", "symbol": "square"},
    }

    y_values = list(low_price) + list(high_price) + [v["y"] for v in forecast_data.values()]
    y_min = float(np.min(y_values))
    y_max = float(np.max(y_values))
    padding = (y_max - y_min) * 0.18 if y_max > y_min else y_max * 0.05

    fig = go.Figure()

    # Background forecast zone
    fig.add_vrect(
        x0=29.5,
        x1=31.1,
        fillcolor="rgba(250, 204, 21, 0.075)",
        line_width=0,
        layer="below",
    )

    # Subtle historical zone separator
    fig.add_vline(
        x=29.5,
        line_width=1.8,
        line_dash="dash",
        line_color="rgba(250, 204, 21, 0.75)",
    )

    # High-low range area
    fig.add_trace(go.Scatter(
        x=steps,
        y=low_price,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=steps,
        y=high_price,
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(59, 130, 246, 0.12)",
        line=dict(width=0),
        name="Range High-Low",
        hoverinfo="skip",
    ))

    hover_template = (
        "<b>Window %{x}</b><br>"
        "Harga: <b>Rp %{y:,.2f}</b>"
        "<extra></extra>"
    )

    # High line
    fig.add_trace(go.Scatter(
        x=steps,
        y=high_price,
        name="High",
        mode="lines",
        line=dict(color="#22c55e", width=2.2, dash="dash", shape="spline", smoothing=1.15),
        hovertemplate=hover_template,
    ))

    # Low line
    fig.add_trace(go.Scatter(
        x=steps,
        y=low_price,
        name="Low",
        mode="lines",
        line=dict(color="#f43f5e", width=2.2, dash="dot", shape="spline", smoothing=1.15),
        hovertemplate=hover_template,
    ))

    # Open glow
    fig.add_trace(go.Scatter(
        x=steps,
        y=open_price,
        mode="lines",
        line=dict(color="rgba(59, 130, 246, 0.22)", width=12, shape="spline", smoothing=1.15),
        hoverinfo="skip",
        showlegend=False,
    ))

    # Open main line
    fig.add_trace(go.Scatter(
        x=steps,
        y=open_price,
        name="Open",
        mode="lines+markers",
        line=dict(color="#3b82f6", width=3.4, shape="spline", smoothing=1.15),
        marker=dict(size=5, color="#60a5fa", line=dict(color="#020617", width=1.2)),
        hovertemplate=hover_template,
    ))

    # Forecast markers
    for model_name, item in forecast_data.items():
        delta = ((item["y"] - open_price[-1]) / open_price[-1]) * 100
        sign = "+" if delta >= 0 else ""

        # Connector line from latest open to forecast
        fig.add_trace(go.Scatter(
            x=[30, item["x"]],
            y=[open_price[-1], item["y"]],
            mode="lines",
            line=dict(color=item["color"], width=2.3, dash="dash"),
            showlegend=False,
            hoverinfo="skip",
        ))

        # Glow marker
        fig.add_trace(go.Scatter(
            x=[item["x"]],
            y=[item["y"]],
            mode="markers",
            marker=dict(color=item["color"], size=42, symbol=item["symbol"], opacity=0.20),
            showlegend=False,
            hoverinfo="skip",
        ))

        # Main marker
        fig.add_trace(go.Scatter(
            x=[item["x"]],
            y=[item["y"]],
            name=f"{model_name} Forecast",
            mode="markers+text",
            marker=dict(
                color=item["color"],
                size=17,
                symbol=item["symbol"],
                line=dict(color="#020617", width=2.4),
            ),
            text=[model_name],
            textposition="top center",
            textfont=dict(family="Inter", size=12, color=item["color"]),
            hovertemplate=(
                f"<b>{model_name} Forecast</b><br>"
                "Prediksi Close: <b>Rp %{y:,.2f}</b><br>"
                f"Delta dari Open terakhir: <b>{sign}{delta:.2f}%</b>"
                "<extra></extra>"
            ),
        ))

    # Professional annotations
    fig.add_annotation(
        x=15,
        y=y_max + padding * 0.35,
        text="<b>HISTORICAL INPUT WINDOW</b>",
        showarrow=False,
        font=dict(color="#94a3b8", size=11, family="Inter"),
    )
    fig.add_annotation(
        x=30.35,
        y=y_min - padding * 0.18,
        text="<b>FORECAST ZONE</b>",
        showarrow=False,
        font=dict(color="#facc15", size=11, family="Inter"),
    )

    # Watermark
    fig.add_annotation(
        x=15,
        y=(y_min + y_max) / 2,
        text="<b>DeepCrypto</b>",
        showarrow=False,
        font=dict(size=72, color="rgba(226, 232, 240, 0.035)", family="Inter"),
        textangle=-18,
    )

    fig.update_layout(
        title=dict(
            text="<b>Fintech Forecast Board</b><br>"
                 "<span style='font-size:12px;color:#94a3b8'>Perbandingan estimasi ARIMA, LSTM, dan GRU terhadap window harga historis</span>",
            x=0.02,
            y=0.98,
            font=dict(size=19, color="#f8fafc", family="Inter"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(2, 6, 23, 0.97)",
        font=dict(family="Inter", color="#e2e8f0"),
        height=680,
        margin=dict(l=24, r=42, t=120, b=70),
        hovermode="closest",
        xaxis=dict(
            title=dict(text="<b>Sequential Time Window</b>", font=dict(color="#94a3b8", size=12)),
            tickmode="linear",
            dtick=1,
            range=[1, 31.1],
            gridcolor="rgba(148, 163, 184, 0.075)",
            zeroline=False,
            showline=True,
            linecolor="rgba(148, 163, 184, 0.18)",
            tickfont=dict(color="#94a3b8", size=11),
        ),
        yaxis=dict(
            title=dict(text="<b>Harga Bitcoin (Rp)</b>", font=dict(color="#94a3b8", size=12)),
            range=[y_min - padding, y_max + padding],
            gridcolor="rgba(148, 163, 184, 0.075)",
            zeroline=False,
            showline=True,
            linecolor="rgba(148, 163, 184, 0.18)",
            side="right",
            tickformat=",.0f",
            tickfont=dict(color="#e2e8f0", size=11),
        ),
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.96)",
            bordercolor="rgba(59, 130, 246, 0.55)",
            font_size=13,
            font_family="Inter",
            font_color="#f8fafc",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0,
            bgcolor="rgba(15, 23, 42, 0.82)",
            bordercolor="rgba(59, 130, 246, 0.20)",
            borderwidth=1,
            font=dict(color="#e2e8f0", size=11),
            itemclick="toggleothers",
            itemdoubleclick="toggle",
        ),
    )

    fig.update_xaxes(
        showspikes=True,
        spikecolor="rgba(96, 165, 250, 0.70)",
        spikethickness=1.3,
        spikedash="dash",
        spikemode="across",
    )
    fig.update_yaxes(
        showspikes=True,
        spikecolor="rgba(96, 165, 250, 0.70)",
        spikethickness=1.3,
        spikedash="dash",
        spikemode="across",
    )

    return fig


# =========================================================
# STREAMLIT APP
# =========================================================
def main():
    st.set_page_config(
        page_title="DeepCrypto Forecast",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # =========================================================
    # CSS DESIGN
    # =========================================================
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Poppins:wght@400;600;700;800&display=swap');

        .stApp {
            background:
                radial-gradient(circle at 20% 0%, rgba(59, 130, 246, 0.16) 0%, transparent 32%),
                radial-gradient(circle at 80% 0%, rgba(250, 204, 21, 0.10) 0%, transparent 26%),
                linear-gradient(180deg, #0f172a 0%, #020617 70%) !important;
            font-family: 'Inter', sans-serif !important;
            color: #f8fafc !important;
        }

        .block-container { padding-top: 1.4rem !important; }

        .glass-card {
            background: rgba(15, 23, 42, 0.72) !important;
            backdrop-filter: blur(18px) saturate(170%);
            -webkit-backdrop-filter: blur(18px) saturate(170%);
            border: 1px solid rgba(51, 65, 85, 0.76);
            border-radius: 18px;
            padding: 22px;
            margin-bottom: 22px;
            box-shadow: 0 22px 55px -25px rgba(0, 0, 0, 0.85);
        }

        .app-title {
            font-family: 'Poppins', sans-serif;
            font-weight: 800;
            font-size: 38px;
            letter-spacing: -1.1px;
            background: linear-gradient(90deg, #f8fafc 0%, #bfdbfe 46%, #facc15 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 8px 0 0 0;
        }

        .badge-live-ai {
            background: rgba(59, 130, 246, 0.13);
            border: 1px solid rgba(96, 165, 250, 0.45);
            color: #93c5fd !important;
            padding: 5px 13px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 1px;
            text-transform: uppercase;
        }

        .metric-card {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.98), rgba(2, 6, 23, 0.96));
            border-radius: 15px;
            padding: 16px 17px;
            border: 1px solid rgba(59, 130, 246, 0.22);
            box-shadow: 0 16px 35px -18px rgba(0,0,0,0.75);
            margin-bottom: 12px;
        }

        .metric-title {
            font-size: 10px;
            color: #94a3b8;
            text-transform: uppercase;
            font-weight: 800;
            letter-spacing: 1px;
            margin-bottom: 6px;
        }

        .metric-value {
            font-size: 19px;
            font-weight: 800;
            color: #ffffff;
            font-family: monospace;
            line-height: 1.4;
        }

        .small-caption {
            font-size: 11px;
            color: #64748b !important;
            line-height: 1.55;
            margin-top: 8px;
        }

        .stTable, table {
            background-color: #0f172a !important;
            color: #e2e8f0 !important;
            border-radius: 10px !important;
            overflow: hidden;
            border: 1px solid #1e293b !important;
        }

        th {
            background-color: #1e293b !important;
            color: #93c5fd !important;
            font-weight: 700 !important;
            border: none !important;
        }

        td { border-bottom: 1px solid #1e293b !important; }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #020617 0%, #0f172a 100%) !important;
            border-right: 1px solid #1e293b !important;
        }

        .stButton>button {
            background: linear-gradient(90deg, #2563eb 0%, #3b82f6 55%, #60a5fa 100%) !important;
            color: #ffffff !important;
            border: none !important;
            font-family: 'Poppins', sans-serif;
            font-weight: 800 !important;
            font-size: 14px !important;
            letter-spacing: 0.35px;
            padding: 14px 28px !important;
            border-radius: 12px !important;
            box-shadow: 0 6px 25px rgba(59, 130, 246, 0.34) !important;
            width: 100%;
        }
        </style>
    """, unsafe_allow_html=True)

    # =========================================================
    # HEADER
    # =========================================================
    st.markdown("""
        <div class="glass-card" style="padding: 26px 28px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:20px;">
                <div>
                    <span class="badge-live-ai">⚡ DeepCrypto Forecast</span>
                    <h1 class="app-title">Fintech Bitcoin Forecast Board</h1>
                    <p style="color:#94a3b8 !important; font-size:13px; margin:6px 0 0 0;">
                        Visualisasi prediksi harga penutupan Bitcoin menggunakan ARIMA, LSTM, dan GRU.
                    </p>
                </div>
                <div style="display:flex; gap:12px; flex-wrap:wrap;">
                    <div style="text-align:right; background:rgba(30,41,59,0.38); padding:12px 18px; border-radius:12px; border:1px solid rgba(148,163,184,0.13);">
                        <div style="font-size:10px; color:#64748b; text-transform:uppercase; font-weight:800; letter-spacing:0.6px;">Model Loaded</div>
                        <div style="font-size:17px; font-weight:900; color:#facc15 !important;">ARIMA • LSTM • GRU</div>
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # =========================================================
    # SIDEBAR INPUT
    # =========================================================
    st.sidebar.markdown("<br><h3 style='font-family:Poppins; font-weight:800;'>⚡ Sesi Input Harga</h3>", unsafe_allow_html=True)
    st.sidebar.markdown("<p style='font-size:12px; color:#cbd5e1;'>Masukkan parameter harga harian berjalan.</p>", unsafe_allow_html=True)
    st.sidebar.markdown("<div style='border-bottom:1px solid #1e293b; margin-bottom:20px;'></div>", unsafe_allow_html=True)

    input_buka = st.sidebar.number_input("Harga Pembukaan / Open (Rp)", min_value=1000000.0, value=1400000000.0, step=1000000.0)
    input_tinggi = st.sidebar.number_input("Harga Tertinggi / High (Rp)", min_value=1000000.0, value=1420000000.0, step=1000000.0)
    input_rendah = st.sidebar.number_input("Harga Terendah / Low (Rp)", min_value=1000000.0, value=1380000000.0, step=1000000.0)

    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.sidebar.button("⚡ EKSEKUSI PREDIKSI 3 MODEL")

    st.sidebar.markdown("<br><p style='font-size:10px; color:#64748b; text-transform:uppercase; font-weight:800; letter-spacing:0.5px;'>AI Engine Status</p>", unsafe_allow_html=True)
    st.sidebar.markdown("""
        <div style='background: rgba(15,23,42,0.62); padding:12px; border-radius:10px; border:1px solid #1e293b; font-size:12px; line-height:1.75;'>
            <span style='color:#fb923c;'>●</span> ARIMA Model Ready<br>
            <span style='color:#facc15;'>●</span> LSTM Model Ready<br>
            <span style='color:#a78bfa;'>●</span> GRU Model Ready<br>
            <span style='color:#60a5fa;'>●</span> Scaler Pipeline Safe
        </div>
    """, unsafe_allow_html=True)

    # Validasi input harga
    if input_tinggi < input_buka or input_tinggi < input_rendah or input_rendah > input_buka:
        st.sidebar.error("Parameter tidak valid. High harus lebih besar/sama dengan Open dan Low, serta Low tidak boleh lebih besar dari Open.")
        return

    # Load model dan scaler
    try:
        scaler_X, scaler_y, model_arima, model_lstm, model_gru = load_saved_artifacts()
    except Exception as e:
        st.error(f"⚠️ Berkas artefak model belum lengkap atau gagal dimuat: {e}")
        st.info("Pastikan folder saved_models berisi scaler_X.pkl, scaler_y.pkl, model_arima.pkl, model_lstm.keras, dan model_gru.keras.")
        return

    col_left, col_right = st.columns([1, 3.15])

    # =========================================================
    # LEFT PANEL
    # =========================================================
    with col_left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='font-size:16px; font-weight:800; margin-bottom:15px; color:#93c5fd !important;'>📋 Parameter Input</h3>", unsafe_allow_html=True)

        grid_data = pd.DataFrame({
            "Indikator Fitur": ["Harga Buka (Open)", "Harga Tertinggi (High)", "Harga Terendah (Low)"],
            "Nilai Kuantitatif": [f"Rp {input_buka:,.2f}", f"Rp {input_tinggi:,.2f}", f"Rp {input_rendah:,.2f}"]
        })
        st.table(grid_data)
        st.markdown('<p class="small-caption">Input ini menjadi data hari ke-30, digabungkan dengan 29 data historis sebelumnya.</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if predict_btn:
            excel_path = "dataset_btc_CoinMarketCap.xlsx"
            historical_3d_features = get_historical_data_3d(excel_path, input_buka, input_tinggi, input_rendah)
            current_input_3d = np.array([[input_buka, input_tinggi, input_rendah]])

            full_window_30_days_X = np.vstack((historical_3d_features, current_input_3d))
            scaled_input_window = scaler_X.transform(full_window_30_days_X)
            final_input_tensor = np.reshape(scaled_input_window, (1, 30, 3))

            with st.spinner("🧠 Menjalankan prediksi ARIMA, LSTM, dan GRU..."):
                time.sleep(0.8)
                pred_arima, pred_lstm, pred_gru = predict_all_models(
                    model_arima,
                    model_lstm,
                    model_gru,
                    scaler_y,
                    final_input_tensor
                )

            prediction_table = pd.DataFrame({
                "Model": ["ARIMA", "LSTM", "GRU"],
                "Prediksi Close": [f"Rp {pred_arima:,.2f}", f"Rp {pred_lstm:,.2f}", f"Rp {pred_gru:,.2f}"],
                "Delta Open": [
                    f"{((pred_arima - input_buka) / input_buka) * 100:.2f}%",
                    f"{((pred_lstm - input_buka) / input_buka) * 100:.2f}%",
                    f"{((pred_gru - input_buka) / input_buka) * 100:.2f}%"
                ]
            })

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("<h3 style='font-size:16px; font-weight:800; color:#facc15 !important;'>🎯 Hasil Prediksi 3 Model</h3>", unsafe_allow_html=True)
            st.table(prediction_table)
            st.markdown('</div>', unsafe_allow_html=True)

            metric_styles = {
                "ARIMA": {"color": "#fb923c", "value": pred_arima},
                "LSTM": {"color": "#facc15", "value": pred_lstm},
                "GRU": {"color": "#a78bfa", "value": pred_gru},
            }

            for model_name, item in metric_styles.items():
                delta_pct = ((item["value"] - input_buka) / input_buka) * 100
                arrow = "▲" if delta_pct >= 0 else "▼"
                st.markdown(f"""
                    <div class="metric-card" style="border-color:{item['color']}; box-shadow:0 0 24px rgba(148,163,184,0.05);">
                        <div class="metric-title" style="color:{item['color']};">{model_name} Forecast</div>
                        <div class="metric-value">Rp {item['value']:,.2f}</div>
                        <div style="font-size:12px; color:{item['color']}; font-weight:800; margin-top:6px;">{arrow} {delta_pct:.2f}% dari Open</div>
                    </div>
                """, unsafe_allow_html=True)

            st.toast("Prediksi dari tiga model berhasil divisualisasikan.", icon="✅")
        else:
            st.markdown("""
                <div class="metric-card" style="text-align:center; padding:44px 20px;">
                    <div style="font-size:42px; margin-bottom:12px;">🌐</div>
                    <div class="metric-title" style="color:#60a5fa !important;">Terminal Standby</div>
                    <p style="font-size:11px; color:#64748b !important; margin-top:8px; line-height:1.6;">
                        Klik tombol eksekusi di sidebar untuk menampilkan hasil prediksi ARIMA, LSTM, dan GRU.
                    </p>
                </div>
            """, unsafe_allow_html=True)

    # =========================================================
    # RIGHT PANEL - PLOTLY CHART 3 MODEL
    # =========================================================
    with col_right:
        if predict_btn:
            fig = create_fintech_forecast_chart(full_window_30_days_X, pred_arima, pred_lstm, pred_gru)

            st.markdown('<div class="glass-card" style="padding:10px 12px 2px 12px;">', unsafe_allow_html=True)
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": "deepcrypto_forecast_board",
                        "height": 900,
                        "width": 1500,
                        "scale": 2,
                    },
                },
            )
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="glass-card" style="height:650px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; background:rgba(2,6,23,0.78) !important; border:1px dashed rgba(148,163,184,0.2);">', unsafe_allow_html=True)
            st.markdown("""
                <div style="font-size:62px; margin-bottom:15px; opacity:0.28;">📈</div>
                <h4 style="color:#94a3b8 !important; font-family:Inter; font-weight:800;">Fintech Analytics Board</h4>
                <p style="font-size:12px; color:#64748b !important; max-width:430px; margin:8px auto 0 auto; line-height:1.6;">
                    Grafik akan menampilkan perbandingan hasil prediksi dari tiga model: ARIMA, LSTM, dan GRU.
                </p>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # =========================================================
    # FOOTER
    # =========================================================
    st.markdown("""
        <div style="text-align:center; margin-top:48px; padding:24px; border-top:1px solid rgba(30,41,59,0.7); color:#475569; font-size:11px; font-weight:700; letter-spacing:0.5px; font-family:Inter;">
            <b>DeepCrypto Forecast © 2026</b> • Bitcoin Forecasting using ARIMA, LSTM, and GRU
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
