import streamlit as st # type: ignore
import pandas as pd # type: ignore
import joblib # type: ignore
import os

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Predicción Hotelera", page_icon="🏨", layout="centered")

# --- RUTAS DE LOS MODELOS ---
# Asumimos que se ejecuta desde la raíz del proyecto
MODEL_PATH = os.path.join("Models", "trained_model.pkl")
SCALER_PATH = os.path.join("Models", "scaler.pkl")

# --- TÍTULO Y DESCRIPCIÓN ---
st.title("🏨 Predicción de Satisfacción del Cliente")
st.markdown("""
Esta aplicación utiliza un modelo de **Machine Learning (Random Forest)** para predecir si un cliente
tendrá una **Satisfacción Alta (Score >= 9)** basándose en su reseña y datos del hotel.
""")

# --- CARGA DE MODELOS (CON CACHÉ) ---
@st.cache_resource
def load_models():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except Exception as e:
        st.error(f"Error cargando modelos: {e}")
        return None, None

model, scaler = load_models()

# --- VERIFICACIÓN DE CARGA ---
if model is None:
    st.error("❌ ERROR CRÍTICO: No se encuentran los archivos del modelo.")
    st.warning("Asegúrate de haber ejecutado 'python3 src/Training.py' y de que existen 'Models/trained_model.pkl' y 'Models/scaler.pkl'.")
    st.stop() # Detiene la app aquí si no hay modelo

# --- BARRA LATERAL (INPUTS) ---
st.sidebar.header("📝 Datos de la Reseña")

with st.sidebar.form("user_inputs"):
    st.subheader("Datos Numéricos")
    avg_score = st.slider("Nota Media del Hotel (Average Score)", 5.0, 10.0, 8.4, step=0.1)
    total_reviews = st.number_input("Reviews previas del usuario", min_value=0, max_value=500, value=5)
    days_since = st.number_input("Días desde la reseña", min_value=0, max_value=2000, value=10)
    
    st.subheader("Análisis de Texto (Simulado)")
    pos_words = st.number_input("Cantidad palabras positivas", 0, 500, 15)
    neg_words = st.number_input("Cantidad palabras negativas", 0, 500, 5)
    
    st.subheader("Temas Mencionados")
    col_a, col_b, col_c = st.columns(3)
    check_staff = st.checkbox("Menciona Staff/Servicio", value=True)
    check_room = st.checkbox("Menciona Habitación", value=False)
    check_loc = st.checkbox("Menciona Ubicación", value=False)
    
    submit_btn = st.form_submit_button("🔮 Predecir Satisfacción")

# --- LÓGICA DE PREDICCIÓN ---
if submit_btn:
    # 1. Crear DataFrame con el MISMO orden que en el entrenamiento
    input_data = pd.DataFrame({
        'Average_Score': [avg_score],
        'Total_Number_of_Reviews_Reviewer_Has_Given': [total_reviews],
        'pos_word_count': [pos_words],
        'neg_word_count': [neg_words],
        'menciona_staff': [1 if check_staff else 0],
        'menciona_room': [1 if check_room else 0],
        'menciona_location': [1 if check_loc else 0],
        'days_since_review': [days_since]
    })
    
    # 2. Escalar los datos (importante)
    try:
        input_scaled = scaler.transform(input_data)
        
        # 3. Predecir
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1] # Probabilidad de clase 1 (Alta satisfacción)
        
        st.divider()
        st.subheader("Resultados del Análisis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Probabilidad de Alta Satisfacción", f"{probability:.1%}")
            
        with col2:
            if prediction == 1:
                st.success("✅ **CLIENTE SATISFECHO**\n\nSe predice una nota alta (>=9).")
            else:
                st.error("⚠️ **RIESGO DE INSATISFACCIÓN**\n\nSe predice una nota baja (<9).")
                
        # Mostrar feature importance si es posible
        if hasattr(model, "feature_importances_"):
            with st.expander("Ver qué factores influyeron más"):
                importances = pd.Series(model.feature_importances_, index=input_data.columns)
                st.bar_chart(importances.sort_values(ascending=False))
                
    except Exception as e:
        st.error(f"Error durante la predicción: {e}")