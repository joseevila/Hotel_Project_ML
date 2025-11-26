import pandas as pd # type: ignore
import os
import joblib # type: ignore
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore
from sklearn.metrics import classification_report, confusion_matrix # type: ignore
from sklearn.cluster import KMeans # type: ignore

# --- RUTAS ACTUALIZADAS A 'Data' (Mayúscula) ---
TEST_FILE = os.path.join("Data", "test", "test.csv")
MODEL_PATH = os.path.join("models", "final_model.pkl")
FULL_DATA_PATH = os.path.join("Data", "processed", "hotel_reviews_clean_enriched.csv")
MODELS_DIR = "models"

def run_evaluation():
    print("--- Evaluación Supervisada ---")
    
    if not os.path.exists(TEST_FILE):
        print(f"❌ Error: No existe {TEST_FILE}. Ejecuta training.py primero.")
        return

    df_test = pd.read_csv(TEST_FILE)
    target = 'target' # Usamos 'target' porque así es como lo guardó el script de training en el CSV
    
    X_test = df_test.drop(columns=[target])
    y_test = df_test[target]

    model = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)
    
    print("\nReporte de Clasificación:")
    print(classification_report(y_test, y_pred))
    
    # Matriz de Confusión
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Matriz de Confusión - Modelo Final")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"))
    print("✅ Gráfico de Matriz de Confusión guardado.")

    # Clustering (No Supervisado)
    print("\n--- Ejecutando Clustering (K-Means) ---")
    df_full = pd.read_csv(FULL_DATA_PATH)
    
    hotel_stats = df_full.groupby('Hotel_Name')[['Average_Score', 'menciona_staff']].mean()
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(hotel_stats)
    
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_model.pkl"))
    print("✅ Evaluación completa.")

if __name__ == "__main__":
    run_evaluation() 