import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# CONFIG
st.set_page_config(
    page_title="Manutenção Preditiva Industrial",
    page_icon="🏭",
    layout="wide"
)

# CSS personalizado
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Fundo escuro industrial */
  .stApp { background-color: #0d1117; color: #e6edf3; }
  section[data-testid="stSidebar"] { background-color: #161b22 !important; border-right: 1px solid #30363d; }
  section[data-testid="stSidebar"] * { color: #e6edf3 !important; }

  /* Header */
  .hero-header {
    background: linear-gradient(135deg, #1a2332 0%, #0d1117 60%, #1a1a2e 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 28px 32px 20px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
  }
  .hero-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #f78166, #ff8c42, #ffd700);
  }
  .hero-title {
    font-size: 1.6rem; font-weight: 700; color: #e6edf3;
    margin: 0 0 4px; letter-spacing: -0.3px;
  }
  .hero-sub { font-size: 0.88rem; color: #8b949e; margin: 0; }
  .hero-badge {
    display: inline-block;
    background: #1f2937; border: 1px solid #374151;
    border-radius: 20px; padding: 3px 12px;
    font-size: 0.72rem; color: #9ca3af; margin-top: 12px;
    font-family: 'JetBrains Mono', monospace;
  }

  /* Section labels */
  .section-label {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 1.5px;
    text-transform: uppercase; color: #8b949e;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px; margin: 20px 0 14px;
  }

  /* Metric cards */
  .metric-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 18px 20px;
    text-align: center;
  }
  .metric-card .label { font-size: 0.72rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 6px; }
  .metric-card .value { font-size: 1.9rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }

  /* Resultado */
  .result-alert {
    border-radius: 10px; padding: 22px 26px; margin-top: 8px;
    border-left: 4px solid;
  }
  .result-alert.falha {
    background: #2d1b1b; border-color: #f85149;
  }
  .result-alert.normal {
    background: #1b2d1b; border-color: #3fb950;
  }
  .result-title { font-size: 1.15rem; font-weight: 700; margin-bottom: 6px; }
  .result-desc  { font-size: 0.85rem; color: #8b949e; }

  /* Barra de probabilidade */
  .prob-bar-bg {
    background: #21262d; border-radius: 6px; height: 10px;
    margin: 12px 0 4px; overflow: hidden;
  }
  .prob-bar-fill {
    height: 100%; border-radius: 6px;
    transition: width 0.6s ease;
  }
  .prob-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem; color: #8b949e;
    display: flex; justify-content: space-between;
  }

  /* Inputs */
  .stNumberInput > div > div > input,
  .stSelectbox > div > div > div {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 6px !important;
  }
  .stSlider [data-baseweb="slider"] { color: #f78166 !important; }

  /* Botão */
  .stButton > button {
    background: linear-gradient(135deg, #f78166, #ff8c42) !important;
    color: #0d1117 !important; border: none !important;
    font-weight: 700 !important; border-radius: 8px !important;
    padding: 12px 0 !important; font-size: 0.95rem !important;
    width: 100% !important; letter-spacing: 0.3px;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.88 !important; }

  /* Histórico */
  .hist-item {
    background: #161b22; border: 1px solid #21262d;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 0.8rem; display: flex;
    justify-content: space-between; align-items: center;
  }
  .hist-falha { border-left: 3px solid #f85149; }
  .hist-normal { border-left: 3px solid #3fb950; }
  .hist-tag-f { color: #f85149; font-weight: 600; }
  .hist-tag-n { color: #3fb950; font-weight: 600; }

  /* Sensor gauge */
  .gauge-row { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }
  .gauge-chip {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 6px; padding: 8px 12px; flex: 1; min-width: 100px;
  }
  .gauge-chip .g-label { font-size: 0.65rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.6px; }
  .gauge-chip .g-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem; font-weight: 600; margin-top: 2px;
  }
  .g-ok   { color: #3fb950; }
  .g-warn { color: #ffd700; }
  .g-crit { color: #f85149; }
</style>
""", unsafe_allow_html=True)


# Carregar modelo
@st.cache_resource(show_spinner=False)
def load_artifacts():
    base = st.session_state.get("base_path", ".")
    modelo       = joblib.load(os.path.join(base, "modelo_falhas.pkl"))
    preprocessor = joblib.load(os.path.join(base, "preprocessor.pkl"))
    return modelo, preprocessor

# Constantes do domínio (conforme célula 85 do notebook)
COLUNAS_NUMERICAS    = ["temp_bearing_degC","temp_motor_degC","vibration_h_mms",
                         "vibration_v_mms","oil_pressure_bar","load_pct",
                         "shaft_rpm","power_consumption_kw"]
COLUNAS_CATEGORICAS  = ["machine_type","criticality"]
COLUNAS_SENSORES     = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS

LIMIARES = {                         # (normal_max, warn_max)
    "temp_bearing_degC":   (75,  90),
    "temp_motor_degC":     (80,  95),
    "vibration_h_mms":     (5.0, 8.0),
    "vibration_v_mms":     (4.5, 7.0),
    "oil_pressure_bar":    (None, None),   # quanto menor, pior
    "load_pct":            (75,  90),
    "shaft_rpm":           (None, None),
    "power_consumption_kw":(55,  75),
}

def status_sensor(col, val):
    lo, hi = LIMIARES.get(col, (None, None))
    if lo is None:
        return "g-ok"
    if val <= lo:
        return "g-ok"
    if val <= hi:
        return "g-warn"
    return "g-crit"

# Session state
if "historico" not in st.session_state:
    st.session_state.historico = []
if "base_path" not in st.session_state:
    st.session_state.base_path = "."


# SIDEBAR
with st.sidebar:
    st.markdown("### ⚙️ Configuração")
    st.session_state.base_path = st.text_input(
        "Caminho dos artefatos",
        value=st.session_state.base_path,
        help="Pasta onde estão modelo_falhas.pkl e preprocessor.pkl (padrão: pasta atual do app.py)"
    )

    threshold = st.slider(
        "Limiar de alerta (%)",
        min_value=10, max_value=90, value=40, step=5,
        help="Probabilidade acima deste valor dispara o alerta de falha."
    )

    st.markdown("---")
    st.markdown("### 📋 Sobre o Modelo")
    st.markdown("""
**Algoritmo:** XGBoost
**Dataset:** 219.000 registros industriais
**Features:** 8 sensores físicos + tipo + criticidade
**Estratégia:** `scale_pos_weight=9` para ~10% de falhas
**Métrica-guia:** F1-Score da classe Falha
""")
    st.markdown("---")
    st.caption("Previsão de Falhas Industriais · CRISP-DM")

# HERO
st.markdown("""
<div class="hero-header">
  <div class="hero-title">🏭 Sistema de Manutenção Preditiva</div>
  <div class="hero-sub">Detecção antecipada de falhas em equipamentos industriais via XGBoost</div>
  <span class="hero-badge">CRISP-DM · Etapa 6 — Implantação</span>
</div>
""", unsafe_allow_html=True)


# LAYOUT PRINCIPAL
col_inputs, col_result = st.columns([1.15, 1], gap="large")

with col_inputs:
    #  Identificação
    st.markdown('<div class="section-label">Identificação do Equipamento</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        machine_type = st.selectbox(
            "Tipo de máquina",
            ["Pump", "Compressor", "Motor", "Conveyor", "Fan"],
            help="Tipo do equipamento monitorado"
        )
    with c2:
        criticality = st.selectbox(
            "Criticidade",
            ["A", "B", "C"],
            help="A = crítica, B = importante, C = auxiliar"
        )

    # Temperatura
    st.markdown('<div class="section-label">Temperatura</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        temp_bearing = st.number_input("Rolamento (°C)", 20.0, 150.0, 65.0, step=0.5)
    with c2:
        temp_motor   = st.number_input("Motor (°C)",     20.0, 150.0, 70.0, step=0.5)

    # Vibração
    st.markdown('<div class="section-label">Vibração</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        vib_h = st.number_input("Horizontal (mm/s)", 0.0, 30.0, 4.0, step=0.1)
    with c2:
        vib_v = st.number_input("Vertical (mm/s)",   0.0, 30.0, 3.5, step=0.1)

    # Operação
    st.markdown('<div class="section-label">Parâmetros Operacionais</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        oil_press = st.number_input("Pressão do óleo (bar)", 0.0, 15.0, 5.0, step=0.1)
        shaft_rpm = st.number_input("Rotação do eixo (RPM)", 0.0, 5000.0, 1500.0, step=10.0)
    with c2:
        load_pct  = st.slider("Carga operacional (%)", 0, 100, 65)
        power_kw  = st.number_input("Consumo (kW)", 0.0, 200.0, 40.0, step=1.0)

    # Painel de sensores
    st.markdown('<div class="section-label">Painel de Leituras</div>', unsafe_allow_html=True)
    vals = {
        "temp_bearing_degC": temp_bearing,
        "temp_motor_degC":   temp_motor,
        "vibration_h_mms":   vib_h,
        "vibration_v_mms":   vib_v,
        "oil_pressure_bar":  oil_press,
        "load_pct":          load_pct,
        "shaft_rpm":         shaft_rpm,
        "power_consumption_kw": power_kw,
    }
    labels = {
        "temp_bearing_degC":"Rolamento","temp_motor_degC":"Motor",
        "vibration_h_mms":"Vib H","vibration_v_mms":"Vib V",
        "oil_pressure_bar":"Pressão","load_pct":"Carga",
        "shaft_rpm":"RPM","power_consumption_kw":"Potência"
    }
    units = {
        "temp_bearing_degC":"°C","temp_motor_degC":"°C",
        "vibration_h_mms":"mm/s","vibration_v_mms":"mm/s",
        "oil_pressure_bar":"bar","load_pct":"%",
        "shaft_rpm":"rpm","power_consumption_kw":"kW"
    }

    row1 = list(vals.items())[:4]
    row2 = list(vals.items())[4:]

    chips1 = ""
    for col_name, v in row1:
        cls = status_sensor(col_name, v)
        chips1 += f'<div class="gauge-chip"><div class="g-label">{labels[col_name]}</div><div class="g-val {cls}">{v:.1f} <span style="font-size:0.65rem;color:#8b949e">{units[col_name]}</span></div></div>'
    st.markdown(f'<div class="gauge-row">{chips1}</div>', unsafe_allow_html=True)

    chips2 = ""
    for col_name, v in row2:
        cls = status_sensor(col_name, v)
        chips2 += f'<div class="gauge-chip"><div class="g-label">{labels[col_name]}</div><div class="g-val {cls}">{v:.1f} <span style="font-size:0.65rem;color:#8b949e">{units[col_name]}</span></div></div>'
    st.markdown(f'<div class="gauge-row">{chips2}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    analisar = st.button("🔍  Analisar Risco de Falha")


# COLUNA DE RESULTADO
with col_result:
    st.markdown('<div class="section-label">Resultado da Análise</div>', unsafe_allow_html=True)

    if analisar:
        try:
            modelo, preprocessor = load_artifacts()

            entrada = pd.DataFrame([{
                "temp_bearing_degC":    temp_bearing,
                "temp_motor_degC":      temp_motor,
                "vibration_h_mms":      vib_h,
                "vibration_v_mms":      vib_v,
                "oil_pressure_bar":     oil_press,
                "load_pct":             load_pct,
                "shaft_rpm":            shaft_rpm,
                "power_consumption_kw": power_kw,
                "machine_type":         machine_type,
                "criticality":          criticality,
            }])

            # Garantir mesma ordem que o treino
            entrada = entrada[COLUNAS_SENSORES]

            X_proc     = preprocessor.transform(entrada)
            prob_falha = float(modelo.predict_proba(X_proc)[0, 1])
            pred       = int(prob_falha * 100 >= threshold)

            # Resultado principal
            pct = int(prob_falha * 100)
            bar_color = "#f85149" if pred else "#3fb950"

            if pred:
                st.markdown(f"""
<div class="result-alert falha">
  <div class="result-title">⚠️ RISCO DE FALHA DETECTADO</div>
  <div class="result-desc">O equipamento apresenta padrões que precedem uma falha.
  Recomenda-se inspeção imediata.</div>
</div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
<div class="result-alert normal">
  <div class="result-title">✅ OPERAÇÃO NORMAL</div>
  <div class="result-desc">Nenhuma anomalia crítica detectada com base nas leituras
  dos sensores informados.</div>
</div>""", unsafe_allow_html=True)

            # Barra de probabilidade
            st.markdown(f"""
<br>
<div style="margin-bottom:4px; font-size:0.78rem; color:#8b949e; font-weight:600">
  PROBABILIDADE DE FALHA
</div>
<div class="prob-bar-bg">
  <div class="prob-bar-fill" style="width:{pct}%; background:{bar_color}"></div>
</div>
<div class="prob-label">
  <span>0%</span>
  <span style="color:{bar_color}; font-weight:700; font-size:1.1rem">{pct}%</span>
  <span>100%</span>
</div>
<div style="font-size:0.72rem; color:#8b949e; margin-top:6px">
  Limiar configurado: {threshold}% &nbsp;|&nbsp; Modelo: XGBoost
</div>
""", unsafe_allow_html=True)

            #  Métricas rápidas
            st.markdown('<div class="section-label" style="margin-top:24px">Detalhamento</div>', unsafe_allow_html=True)
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                st.markdown(f"""
<div class="metric-card">
  <div class="label">P(Falha)</div>
  <div class="value" style="color:{bar_color}">{pct}%</div>
</div>""", unsafe_allow_html=True)
            with mc2:
                risco_txt = "ALTO" if pct >= 60 else ("MÉDIO" if pct >= threshold else "BAIXO")
                risco_cor = "#f85149" if pct >= 60 else ("#ffd700" if pct >= threshold else "#3fb950")
                st.markdown(f"""
<div class="metric-card">
  <div class="label">Nível de Risco</div>
  <div class="value" style="color:{risco_cor}; font-size:1.3rem">{risco_txt}</div>
</div>""", unsafe_allow_html=True)
            with mc3:
                sensor_criticos = sum(
                    1 for c, v in vals.items()
                    if status_sensor(c, v) == "g-crit"
                )
                st.markdown(f"""
<div class="metric-card">
  <div class="label">Sensores Críticos</div>
  <div class="value" style="color:{'#f85149' if sensor_criticos > 0 else '#3fb950'}">{sensor_criticos}</div>
</div>""", unsafe_allow_html=True)

            # Adicionar ao histórico
            st.session_state.historico.insert(0, {
                "ts":      pd.Timestamp.now().strftime("%H:%M:%S"),
                "maquina": machine_type,
                "crit":    criticality,
                "prob":    pct,
                "status":  "FALHA" if pred else "NORMAL",
            })
            st.session_state.historico = st.session_state.historico[:8]

        except FileNotFoundError:
            st.error("⚠️ Arquivos do modelo não encontrados. Verifique o caminho na barra lateral e rode a célula 6.1 do notebook para gerar modelo_falhas.pkl e preprocessor.pkl.")
        except Exception as e:
            st.error(f"Erro ao carregar o modelo: {e}")
    else:
        st.markdown("""
<div style="background:#161b22; border:1px dashed #30363d; border-radius:10px;
     padding:40px 20px; text-align:center; color:#8b949e; margin-top:8px">
  <div style="font-size:2.5rem; margin-bottom:12px">📡</div>
  <div style="font-weight:600; margin-bottom:6px; color:#e6edf3">Aguardando leitura</div>
  <div style="font-size:0.83rem">
    Preencha os parâmetros dos sensores<br>e clique em <strong>Analisar Risco de Falha</strong>
  </div>
</div>
""", unsafe_allow_html=True)

    # Histórico de análises
    if st.session_state.historico:
        st.markdown('<div class="section-label" style="margin-top:28px">Histórico da Sessão</div>', unsafe_allow_html=True)
        for h in st.session_state.historico:
            cls   = "hist-falha" if h["status"] == "FALHA" else "hist-normal"
            tcls  = "hist-tag-f" if h["status"] == "FALHA" else "hist-tag-n"
            st.markdown(f"""
<div class="hist-item {cls}">
  <span>{h["ts"]} · {h["maquina"]} ({h["crit"]})</span>
  <span>
    <span style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:#8b949e">{h["prob"]}%</span>
    &nbsp;
    <span class="{tcls}">{h["status"]}</span>
  </span>
</div>""", unsafe_allow_html=True)

        if st.button("🗑️  Limpar histórico", key="clear"):
            st.session_state.historico = []
            st.rerun()
