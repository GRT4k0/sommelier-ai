import json, os, sys, urllib.request
from pathlib import Path
from typing import Literal
sys.path.append(str(Path(__file__).parent))
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import engine

app = FastAPI(title="Sommelier AI")

class Query(BaseModel):
    direction: Literal["food", "wine"]
    id: str
    prefs: dict = {}
    feedback: dict[str, float] = {}

class Pair(BaseModel):
    food: str
    wine: str

SYSTEM = ("You are a sommelier explaining one pairing. Use ONLY the JSON facts provided. Do not invent wine "
          "characteristics, prices, producers or pairing facts, and do not change or restate the score. In under 110 words "
          "say why they work, which flavours matter, whether it balances or contrasts, and one serving tip. "
          "If the rules show a weak match, say so honestly.")

def gemini(prompt):
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": [{"parts": [{"text": prompt}]}]}
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req, timeout=60) as r:
        return "".join(p.get("text", "") for p in json.load(r)["candidates"][0]["content"]["parts"])

@app.get("/api/catalog")
def catalog():
    return {"foods": list(engine.FOODS.values()), "wines": list(engine.WINES.values())}

@app.post("/api/recommend")
def recommend(q: Query):
    try: return engine.recommend(q.direction, q.id, q.prefs, q.feedback)
    except KeyError: raise HTTPException(404, "Unknown item. Choose one from the list.")

@app.post("/api/explain")
def explain(p: Pair):
    f, w = engine.FOODS.get(p.food), engine.WINES.get(p.wine)
    if not f or not w: raise HTTPException(404, "Unknown food or wine.")
    why = engine.rules(f, w)[1]
    try:
        text = gemini("Facts: " + json.dumps({"food": f, "wine": w, "matched_rules": why, "scale": "0-5"}))
        if text: return {"source": "Gemini", "text": text}
    except Exception as e:   # missing key, quota, timeout or bad response
        print("Gemini unavailable:", type(e).__name__)
    text = f"{w['name']} with {f['name']}: " + ("; ".join(why) or "no strong pairing rule applies") + "."
    return {"source": "Rule-based fallback", "text": text}

public = Path(__file__).parent.parent / "public"
if public.exists(): app.mount("/", StaticFiles(directory=public, html=True))
