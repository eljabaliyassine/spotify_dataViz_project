import pandas as pd
import numpy as np

# ==========================================
# 1️⃣ LOAD DATA
# ==========================================
INPUT_FILE = "cleaned_dataset.csv"
OUTPUT_FILE = "spotify_cleaned_featured.csv"

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded:", df.shape)

# ==========================================
# 2️⃣ CLEAN COLUMN NAMES
# ==========================================
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# ==========================================
# 3️⃣ CONVERT NUMERIC COLUMNS
# ==========================================
numeric_columns = [
    "danceability","energy","loudness","speechiness",
    "acousticness","instrumentalness","liveness",
    "valence","tempo","duration_min","views",
    "likes","comments","stream","energyliveness"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# 4️⃣ HANDLE MISSING VALUES
# ==========================================
for col in numeric_columns:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

cat_cols = df.select_dtypes(include="object").columns
df[cat_cols] = df[cat_cols].fillna("Unknown")

# ==========================================
# 5️⃣ REMOVE DUPLICATES
# ==========================================
df.drop_duplicates(subset=["artist", "track"], inplace=True)

# ==========================================
# 6️⃣ FEATURE ENGINEERING – ADD CATEGORIES
# ==========================================

# 🎵 ENERGY CATEGORY
df["energy_level"] = pd.cut(
    df["energy"],
    bins=[0, 0.4, 0.7, 1.0],
    labels=["Low Energy", "Medium Energy", "High Energy"]
)

# 🔊 LOUDNESS CATEGORY (dB)
df["loudness_level"] = pd.cut(
    df["loudness"],
    bins=[-60, -20, -10, 0],
    labels=["Quiet", "Normal", "Very Loud"]
)

# 🕺 DANCEABILITY CATEGORY
df["danceability_level"] = pd.cut(
    df["danceability"],
    bins=[0, 0.4, 0.7, 1.0],
    labels=["Low Dance", "Medium Dance", "High Dance"]
)

# ⏱️ TEMPO CATEGORY (BPM)
df["tempo_category"] = pd.cut(
    df["tempo"],
    bins=[0, 90, 120, 200],
    labels=["Slow", "Medium", "Fast"]
)

# 😊 MOOD CATEGORY (VALENCE)
df["mood"] = pd.cut(
    df["valence"],
    bins=[0, 0.4, 0.7, 1.0],
    labels=["Sad", "Neutral", "Happy"]
)

# ⭐ POPULARITY CATEGORY (STREAMS)
df["popularity_level"] = pd.qcut(
    df["stream"],
    q=3,
    labels=["Low Popularity", "Medium Popularity", "High Popularity"]
)

# 📊 ENGAGEMENT RATE
df["engagement_rate"] = (df["likes"] + df["comments"]) / df["views"]

# ⏳ DURATION CATEGORY
df["duration_category"] = pd.cut(
    df["duration_min"],
    bins=[0, 3, 5, 10],
    labels=["Short", "Medium", "Long"]
)

# ==========================================
# 7️⃣ FINAL CHECK
# ==========================================
print("Final dataset shape:", df.shape)
print(df[[
    "energy","energy_level",
    "loudness","loudness_level",
    "danceability","danceability_level",
    "tempo","tempo_category",
    "valence","mood",
    "stream","popularity_level"
]].head())

# ==========================================
# 8️⃣ SAVE CLEAN DATASET
# ==========================================
df.to_csv(OUTPUT_FILE, index=False)
print("✅ Cleaned & enriched dataset saved as:", OUTPUT_FILE)
