"""
app.py
Dashboard de Mantenimiento Predictivo con Streamlit + Órdenes de Trabajo con Groq
"""
import random
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")


# ---------- B. Cargar el modelo (solo depende del .pkl, no del CSV) ----------
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

ESTADOS = {
    0: "Operación Normal",
    1: "Mantenimiento Preventivo",
    2: "Fallo Crítico",
}

# ---------- Controles en la barra lateral ----------
st.sidebar.header("🎛️ Lecturas de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 110.0, 60.0, 0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, 0.1)
horas = st.sidebar.number_input("Horas de operación", 0, 6000, 300, 10)
presion = st.sidebar.slider("Presión (PSI)", 80.0, 160.0, 92.0, 0.5)

st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")

# ---------- Tarjetas de métricas ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

# ---------- Predicción ----------
entrada = pd.DataFrame(
    [[temperatura, vibracion, horas, presion]],
    columns=["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"],
)
estado = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
prob_estado = probabilidades[list(modelo.classes_).index(estado)] * 100

st.subheader("📊 Diagnóstico del Modelo de ML")
mensaje = f"Estado {estado} – {ESTADOS[estado]} (probabilidad: {prob_estado:.1f}%)"
if estado == 0:
    st.success(f"✅ {mensaje}")
elif estado == 1:
    st.warning(f"⚠️ {mensaje}")
else:
    st.error(f"🚨 {mensaje}")

with st.expander("Ver probabilidades por clase"):
    for clase, p in zip(modelo.classes_, probabilidades):
        st.write(f"{ESTADOS[int(clase)]}: {p * 100:.1f}%")
        st.progress(float(p))

# ---------- C. Orden de Trabajo con Groq ----------
st.subheader("🛠️ Orden de Trabajo / Dictamen (Groq IA)")

SYSTEM_PROMPT = (
    "Eres el Jefe de Mantenimiento Industrial de una planta de manufactura "
    "automatizada. Respondes en español, de forma técnica, clara y concisa."
)


def construir_prompt(estado, prob):
    lecturas = (
        f"Temperatura: {temperatura} °C, Vibración: {vibracion} mm/s, "
        f"Horas de operación: {horas}, Presión: {presion} PSI. "
        f"Diagnóstico del modelo: {ESTADOS[estado]} (probabilidad {prob:.1f}%)."
    )
    if estado == 0:
        return (
            f"{lecturas}\nEmite un dictamen breve (máximo 4 líneas) de monitoreo "
            "preventivo de rutina, indicando que el equipo opera normalmente."
        )
    folio = f"OT-{datetime.now():%Y%m%d}-{random.randint(1000, 9999)}"
    urgencia = (
        "URGENTE: incluye protocolo de paro inmediato del equipo."
        if estado == 2
        else "Mantenimiento preventivo programado."
    )
    return (
        f"{lecturas}\n{urgencia}\n"
        "Genera una Orden de Trabajo en formato Markdown con exactamente estas secciones:\n"
        f"## Orden de Trabajo\n**Folio:** {folio}\n"
        "### Diagnóstico\n"
        "### Acciones Técnicas (exactamente 3, numeradas)\n"
        "### Equipo de Protección Personal (EPP)\n"
    )


try:
    from groq import Groq

    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    # Detección dinámica de un modelo de chat activo (evita errores 404)
    modelos_activos = [
        m.id
        for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed", "allam", "orpheus"])
    ]
    preferidos = ["llama-3.3-70b", "gpt-oss-120b", "llama", "gpt-oss", "qwen", "kimi"]
    modelo_groq = next(
        (m for p in preferidos for m in modelos_activos if p in m.lower()),
        modelos_activos[0],
    )
    st.caption(f"Modelo Groq activo: `{modelo_groq}`")

    with st.spinner("Generando con Groq..."):
        respuesta = client.chat.completions.create(
            model=modelo_groq,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": construir_prompt(estado, prob_estado)},
            ],
            temperature=0.4,
        )
    st.markdown(respuesta.choices[0].message.content)

except Exception as e:
    # Resiliencia: si falla la API, el diagnóstico de ML sigue visible
    st.info(
        "⚠️ No fue posible conectar con Groq (clave inválida, sin conexión o "
        "límite de peticiones). El diagnóstico de Machine Learning de arriba "
        "sigue siendo válido."
    )
    st.caption(f"Detalle técnico: {type(e).__name__}")
