import streamlit as st
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="Oráculo Pastel 2027", page_icon="🩵", layout="centered")

# --- ESTÉTICA PASTEL AZUL Y LAVANDA (CSS PERSONALIZADO) ---
st.markdown("""
<style>
    /* Fondo degradado azul pastel */
    .stApp {
        background: linear-gradient(135deg, #E0F2FE 0%, #BAE6FD 45%, #EDE9FE 100%);
        color: #1E3A8A;
    }
    /* Títulos en azul marino suave */
    h1, h2, h3, label, .stMarkdown {
        color: #1E3A8A !important;
    }
    /* Cajas de texto e inputs en blanco azulado */
    .stTextInput > div > div > input, .stSelectbox > div > div {
        background-color: #F0F9FF !important;
        color: #1E3A8A !important;
        border: 2px solid #7DD3FC !important;
        border-radius: 12px !important;
    }
    /* Botón principal azul pastel */
    .stButton > button {
        background: linear-gradient(90deg, #60A5FA 0%, #818CF8 100%) !important;
        color: white !important;
        font-weight: bold !important;
        border: none !important;
        border-radius: 20px !important;
        padding: 0.6rem 2rem !important;
        box-shadow: 0 4px 12px rgba(96, 165, 250, 0.4) !important;
    }
    .stButton > button:hover {
        transform: scale(1.03);
    }
    /* Tarjeta de resultado */
    .tarjeta-pastel {
        background-color: rgba(255, 255, 255, 0.78);
        border: 2px solid #93C5FD;
        border-radius: 18px;
        padding: 20px;
        margin-top: 15px;
        box-shadow: 0 8px 20px rgba(147, 197, 253, 0.3);
    }
</style>
""", unsafe_allow_html=True)

st.title("🩵 Oráculo IA de Propósitos 2027 🫧")
st.write("Responde con total sinceridad... mi modelo de Machine Learning analizará tus hábitos y tus propósitos para el nuevo año.")

# --- 1. ENTRENAMIENTO DEL MODELO CON 7 VARIABLES ---
# [uvas, sueno, voluntad, procrastinacion, horas_movil, cafes, num_propositos]
X_train = np.array([
[12, 7, 8, 3, 3, 2, 2],
[11, 7, 8, 2, 2, 1, 1],
[10, 7, 8, 3, 3, 2, 2],
[12, 6, 7, 4, 3, 2, 1],
[6, 5, 2, 9, 7, 4, 3],
[10, 4, 4, 8, 6, 4, 3],
[5, 4, 2, 10, 9, 5, 3],
[9, 6, 5, 7, 6, 3, 3]
])

y_train = np.array([1, 1, 1, 1, 0, 0, 0, 0])

modelo = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=21))
modelo.fit(X_train, y_train)

if "ranking" not in st.session_state:
    st.session_state.ranking = []

# --- 2. CUESTIONARIO COMPLETO ---
st.subheader("🎀 1. Sobre ti")
col1, col2 = st.columns(2)
with col1:
    nombre = st.text_input("Tu nombre o apodo:", "Estrella Azul")
with col2:
    signo_mood = st.selectbox("¿Con qué energía entras en 2027?", [
        "🩵 Modo zen y organizado",
        "✨ Caos creativo pero con ilusión",
        "😴 Solo quiero sobrevivir a enero",
        "🔥 Este año me como el mundo"
    ])

st.subheader("✍️ 2. Tus propósitos para 2027")
p1 = st.text_input("Propósito principal:", placeholder="Ej: Aprobar todo con notaza")
p2 = st.text_input("Segundo propósito (opcional):", placeholder="Ej: Ir al gym sin fallar en febrero")
p3 = st.text_input("Tercer propósito (opcional):", placeholder="Ej: Leer 10 libros o ahorrar para viajar")

st.subheader("🧪 3. El detector de mentiras de la IA")
c1, c2 = st.columns(2)
with c1:
    uvas = st.slider("🍇 ¿Cuántas uvas vas a lograr tragarte?", 0, 12, 12)
    voluntad = st.slider("🦋 Fuerza de voluntad real (1-10)", 1, 10, 7)
    horas_movil = st.slider("📱 Horas al día en TikTok / Instagram", 0, 12, 4)
with c2:
    sueno = st.slider("☁️ Horas que dormirás tras Nochevieja", 0, 12, 6)
    procrastinacion = st.slider("🐌 Nivel de 'ya lo hago mañana' (1-10)", 1, 10, 5)
    cafes = st.slider("🧋 Cafés / Matchas al día para funcionar", 0, 8, 2)

excusa = st.selectbox("¿Cuál es tu excusa favorita cuando abandonas un propósito?", [
    "No tengo tiempo",
    "Empiezo el lunes que viene",
    "Hoy hace demasiado frío / calor",
    "Ninguna, yo nunca abandono 💅"
])

# --- 3. PREDICCIÓN Y VEREDICTO ---
if st.button("🩵 Calcular mi futuro en 2027 🩵"):
    propositos = [p.strip() for p in [p1, p2, p3] if p.strip() != ""]
    
    if not propositos:
        st.error("🫧 ¡Escribe al menos un propósito arriba para que la IA lo analice!")
    else:
        datos = np.array([[uvas, sueno, voluntad, procrastinacion, horas_movil, cafes, len(propositos)]])
        prob_base = modelo.predict_proba(datos)[0][1] * 100
        
        # Ajuste divertido por la excusa elegida
        if "nunca abandono" in excusa:
            prob_base = min(99.0, prob_base + 5)
        elif "lunes" in excusa:
            prob_base = max(5.0, prob_base - 6)

        st.balloons()
        
        st.markdown(f"""
        <div class="tarjeta-pastel">
            <h3>🫧 Veredicto para {nombre}</h3>
            <p><b>Energía:</b> {signo_mood}</p>
            <p><b>Probabilidad global de éxito en 2027:</b> <span style="font-size:1.4em; color:#2563EB;"><b>{prob_base:.1f}%</b></span></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("")
        for i, prop in enumerate(propositos, 1):
            ajuste = 0
            txt = prop.lower()
            if any(w in txt for w in ["gym", "gimnasio", "dieta", "correr", "deporte"]):
                ajuste -= 7
            if any(w in txt for w in ["python", "ia", "estudiar", "leer", "aprender", "aprobar"]):
                ajuste += 7
            if any(w in txt for w in ["siempre", "nunca", "todo", "millonario"]):
                ajuste -= 10
                
            prob_item = min(99.0, max(5.0, prob_base + ajuste - (i - 1) * 4))
            st.write(f"🔹 **{prop}** → **{prob_item:.1f}%** de probabilidad")
            st.progress(int(prob_item))

        st.session_state.ranking.append({
            "Nombre": nombre,
            "Mood": signo_mood.split()[0],
            "Propósitos": len(propositos),
            "Éxito 2027 (%)": round(prob_base, 1)
        })

if st.session_state.ranking:
    st.divider()
    st.subheader("🏆 Ranking Pastel de la Fiesta")
    st.table(st.session_state.ranking)
