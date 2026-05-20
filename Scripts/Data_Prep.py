import os
import pandas as pd

BASE = os.environ.get(
    "PROJECT_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

SRC = os.path.join(BASE, "Data", "personalized_music_recommendation_dataset.csv")
DST = os.path.join(BASE, "Data", "spotify_rec_dataset.csv")

print(f"[PREP] Reading: {SRC}")
df = pd.read_csv(SRC)
print(f"[PREP] Loaded {len(df):,} records")

liked        = df["liked"].fillna(0).astype(float)
play_count   = df["play_count"].fillna(0).clip(0, 7).astype(float)
repeat_count = df["repeat_count"].fillna(0).clip(0, 3).astype(float)

rating = (
    0.5
    + liked        * 2.5
    + (play_count   / 7.0) * 1.5
    + (repeat_count / 3.0) * 0.5
).clip(0.5, 5.0).round(1)

out = pd.DataFrame({
    "user_id":   df["user_id"].astype(str),
    "song_id":   df["song_id"].astype(str),
    "rating":    rating,
    "timestamp": df["timestamp"].astype(str),
})

out = out.dropna()
out = out[out["rating"] > 0]

print(f"[PREP] Output records : {len(out):,}")
print(f"[PREP] Unique users   : {out['user_id'].nunique()}")
print(f"[PREP] Unique songs   : {out['song_id'].nunique()}")
print(f"[PREP] Rating range   : {out['rating'].min()} – {out['rating'].max()}")
print(f"[PREP] Rating mean    : {out['rating'].mean():.2f}")

out.to_csv(DST, index=False)
print(f"[PREP] Saved → {DST}")
