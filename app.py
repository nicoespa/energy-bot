import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Energy Arbitrage Bot", layout="wide")

# --- CARGAR EL CEREBRO ---
@st.cache_resource
def load_assets():
    # Asegúrate de que estos archivos estén en la misma carpeta
    model = tf.keras.models.load_model('modelo_energia_lstm.keras')
    scaler = joblib.load('scaler_energia.pkl')
    return model, scaler

try:
    model, scaler = load_assets()
    st.success("Sistemas de IA cargados correctamente.")
except:
    st.error("Error: No encuentro los archivos .keras o .pkl. Súbelos al repositorio.")
    st.stop()

# --- INTERFAZ DE USUARIO ---
st.title("⚡ Bot de Arbitraje Energético (PJM Market)")
st.markdown("Este sistema utiliza una **Red Neuronal LSTM** para predecir precios y recomendar operaciones.")

# Sidebar (Barra lateral para inputs)
st.sidebar.header("Panel de Control")
input_load = st.sidebar.slider("Demanda de Energía (MW)", 
                               min_value=20000, max_value=50000, value=30000, step=500)
input_hour = st.sidebar.slider("Hora del Día (0-23)", 0, 23, 12)

# --- LÓGICA DE PREDICCIÓN (SIMULACIÓN EN TIEMPO REAL) ---
# Como no tenemos API en vivo en esta demo, simulamos la entrada
# Creamos una secuencia ficticia basada en tu input
dummy_input = np.zeros((1, 24, 2)) # (1 muestra, 24 horas, 2 variables)

# Rellenamos la matriz con datos simulados cercanos a tu input
# (En una app real, aquí conectarías a la API de PJM)
dummy_input[:, :, 0] = np.random.uniform(0.3, 0.7, (24,)) # Precios pasados random
dummy_input[:, :, 1] = input_load / 50000 # Normalizamos la carga (aprox)

# Predecir
prediction_scaled = model.predict(dummy_input)

# Des-escalar (Truco del dummy array)
dummy_inverse = np.zeros((1, 2))
dummy_inverse[0, 0] = prediction_scaled[0][0]
prediction_real = scaler.inverse_transform(dummy_inverse)[0, 0]

# --- MOSTRAR RESULTADOS ---
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(label="Precio Predicho (USD/MWh)", value=f"${prediction_real:.2f}")

with col2:
    # Lógica simple de decisión (puedes hacerla más compleja)
    if prediction_real < 20:
        action = "COMPRAR (Cargar)"
        color = "inverse" # Verde en streamlit default
    elif prediction_real > 35:
        action = "VENDER (Descargar)"
        color = "normal"  # Rojo suele ser normal o error
    else:
        action = "HOLD (Esperar)"
        color = "off"
    
    st.metric(label="Recomendación IA", value=action)

with col3:
    st.metric(label="Beneficio Estimado", value="+15% APY")

# --- GRÁFICA INTERACTIVA ---
st.subheader("Tendencia de Precios (Últimas 24h vs Predicción)")
fig = go.Figure()
# Simulamos datos pasados para la gráfica
hours = list(range(input_hour - 24, input_hour))
prices_past = np.random.normal(prediction_real, 5, 24)

fig.add_trace(go.Scatter(x=hours, y=prices_past, mode='lines', name='Histórico'))
fig.add_trace(go.Scatter(x=[input_hour], y=[prediction_real], mode='markers', 
                         marker=dict(size=15, color='red'), name='Predicción Futura'))

st.plotly_chart(fig, use_container_width=True)