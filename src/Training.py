import pandas as pd # type: ignore
import numpy as np # type: ignore
import os
import joblib # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.ensemble import RandomForestClassifier # type: ignore
from sklearn.linear_model import LogisticRegression # type: ignore

# --- RUTAS ACTUALIZADAS A 'Data' (Mayúscula) ---
PROCESSED_FILE = os.path.join("Data", "processed", "hotel_reviews_clean_enriched.csv")
TRAIN_FILE = os.path.join("Data", "train", "train.csv")
TEST_FILE = os.path.join("Data", "test", "test.csv")
MODELS_DIR = "models" # Models sigue en minúscula (solo Data en mayúscula)

def run_training():
    print("--- Iniciando Entrenamiento ---")
    
    if not os.path.exists(PROCESSED_FILE):
        print(f"❌ Error: Ejecuta data_processing.py primero. No existe {PROCESSED_FILE}")
        return

    df = pd.read_csv(PROCESSED_FILE)

    # 2. Selección de Variables (Features y Target)
    features = [
        'Average_Score', 
        'Total_Number_of_Reviews_Reviewer_Has_Given', # <--- ESTE ES EL QUE FALTABA
        'pos_word_count', 
        'neg_word_count', 
        'menciona_staff', 
        'menciona_room', 
        'menciona_location', 
        'days_since_review'
    ]
    target = 'target_high_satisfaction'

    X = df[features]
    y = df[target]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # División y Guardado de Sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    # Crear subcarpetas si no existen
    os.makedirs(os.path.dirname(TRAIN_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(TEST_FILE), exist_ok=True)

    pd.DataFrame(X_train, columns=features).assign(target=y_train.values).to_csv(TRAIN_FILE, index=False)
    pd.DataFrame(X_test, columns=features).assign(target=y_test.values).to_csv(TEST_FILE, index=False)
    
    print(f"✅ Sets de Train/Test guardados.")

    # Entrenamiento y Guardado de Modelos
    
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train, y_train)
    joblib.dump(lr_model, os.path.join(MODELS_DIR, "trained_model_1.pkl"))

    rf_model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, os.path.join(MODELS_DIR, "final_model.pkl"))

    print(f"✅ Modelos guardados.")

if __name__ == "__main__":
    run_training()