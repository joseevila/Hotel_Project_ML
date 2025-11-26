import pandas as pd #type: ignore
import numpy as np #type: ignore
import os

# --- RUTAS ACTUALIZADAS A 'Data' (Mayúscula) ---
RAW_DATA_PATH = os.path.join("Data", "raw", "Hotel_Reviews.csv")
PROCESSED_DATA_PATH = os.path.join("Data", "processed", "hotel_reviews_clean_enriched.csv")

def load_raw_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ ERROR: Asegúrate de que Hotel_Reviews.csv está en {path}")
    print(f"Cargando desde: {path}...")
    return pd.read_csv(path)

def clean_text(text: str) -> str:
    if pd.isna(text): return ""
    text = str(text).lower().strip()
    return "" if text in ["no negative", "no positive"] else text

def count_words(text: str) -> int:
    return len(str(text).split()) if text else 0

def check_keyword(text: str, keywords: list) -> int:
    for word in keywords:
        if word in text: return 1
    return 0

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("Iniciando Feature Engineering...")
    cols = ['Hotel_Name', 'Review_Date', 'Reviewer_Nationality', 'Positive_Review', 
            'Negative_Review', 'Reviewer_Score', 'lat', 'lng', 
            'Total_Number_of_Reviews_Reviewer_Has_Given', 'Average_Score']
    df = df[[c for c in cols if c in df.columns]].copy()
    
    df.drop_duplicates(inplace=True)
    df['lat'] = df['lat'].fillna(0)
    df['lng'] = df['lng'].fillna(0)
    df['Review_Date'] = pd.to_datetime(df['Review_Date'])
    df['days_since_review'] = (pd.Timestamp.now() - df['Review_Date']).dt.days

    df['pos_clean'] = df['Positive_Review'].apply(clean_text)
    df['neg_clean'] = df['Negative_Review'].apply(clean_text)
    df['pos_word_count'] = df['pos_clean'].apply(count_words)
    df['neg_word_count'] = df['neg_clean'].apply(count_words)

    staff_kw = ["staff", "service", "reception", "friendly", "helpful"]
    room_kw = ["room", "bed", "bath", "dirty", "clean", "noise"]
    loc_kw = ["location", "metro", "center", "walk"]
    
    df['full_text'] = df['pos_clean'] + " " + df['neg_clean']
    df['menciona_staff'] = df['full_text'].apply(lambda x: check_keyword(x, staff_kw))
    df['menciona_room'] = df['full_text'].apply(lambda x: check_keyword(x, room_kw))
    df['menciona_location'] = df['full_text'].apply(lambda x: check_keyword(x, loc_kw))
    
    df['target_high_satisfaction'] = (df['Reviewer_Score'] >= 9).astype(int)
    
    df.drop(columns=['Positive_Review', 'Negative_Review', 'pos_clean', 'neg_clean', 'full_text'], inplace=True, errors='ignore')
    return df

if __name__ == "__main__":
    try:
        df = load_raw_data(RAW_DATA_PATH)
        df_clean = engineer_features(df)
        
        os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
        df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
        print(f"✅ Datos guardados en: {PROCESSED_DATA_PATH}")
    except Exception as e:
        print(f"❌ Error al ejecutar el pipeline: {e}")