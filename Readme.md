# 🏨 Proyecto de Machine Learning: Predicción de Satisfacción Hotelera

## 📋 Descripción del Proyecto
Este proyecto tiene como objetivo predecir la satisfacción del cliente (`Reviewer_Score`) basándose en reseñas de hoteles europeos.

**Hipótesis Principal:**
> "El trato del personal (Staff) es un factor más determinante para conseguir una puntuación alta (High Satisfaction) que las características físicas de la habitación o las instalaciones."

El proyecto incluye un ciclo completo de ML:
1. Ingeniería de características (NLP básico sobre reseñas).
2. Entrenamiento de modelos supervisado (Random Forest).
3. Evaluación y Clustering de hoteles.
4. Una aplicación interactiva en Streamlit.

## 📂 Estructura del Proyecto

```text
Proyecto_Hoteles_ML/
├── Data/
│   ├── Hotel_Reviews.csv             # Dataset Original (Kaggle)
│   ├── hotel_reviews_clean_enriched.csv # Dataset Procesado
│   ├── train.csv / test.csv          # Sets de entrenamiento y test
├── Notebooks/
│   ├── 01_Fuentes.ipynb              # Exploración inicial
│   ├── 02_LimpiezaEDA.ipynb          # Análisis de la hipótesis
│   └── 03_Entrenamiento_Evaluacion.ipynb # Demo del modelado
├── src/
│   ├── Data_processing.py            # Script de limpieza
│   ├── Training.py                   # Script de entrenamiento
│   └── Evaluation.py                 # Script de evaluación
├── Models/
│   ├── trained_model.pkl             # Modelo final serializado
│   └── scaler.pkl                    # Escalador para datos nuevos
├── App_streamlit/
│   └── App.py                        # Aplicación Web
└── docs/
    └── memoria.md                    # Resumen de resultados

