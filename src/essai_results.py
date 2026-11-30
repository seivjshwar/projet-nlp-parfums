import json
from src.recommender import recommend

user_input = {
    "description_libre": "parfum sucré",
    "ambiance_emotionnelle": "doux",
    "families": [],
    "gender": "female",
    "budget": ["€ (< 60€)", "€€ (60-150€)", "€€€ (> 150€)"],
    "moment": "Evening / Night",
    "seasons": ["Spring", "Summer", "Autumn", "Winter"],
    "longevity": 3,
    "sillage": 2,
}

r = recommend(user_input)
print("Clés :", list(r.keys()))
print("--- profile_summary ---")
print(json.dumps(r.get("profile_summary"), indent=2, ensure_ascii=False, default=str))
print("--- 1er parfum ---")
print(json.dumps(r["recommendations"][0], indent=2, ensure_ascii=False, default=str))