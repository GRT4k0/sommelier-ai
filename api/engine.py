"""Hybrid recommender: hand-written pairing rules + TF-IDF cosine similarity + preferences + session feedback.
STARTER CATALOGUE: all values below are manually authored estimates (0-5), not dataset-derived."""
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def rows(keys, text):
    out = {}
    for line in text.strip().splitlines():
        i, *v = line.split("|")
        out[i] = {"id": i, **{k: int(x) if x.isdigit() else x for k, x in zip(keys, v)}}
    return out

# intensity = weight/strength of the dish
FOODS = rows("name cuisine veg fat acid sweet salt spice intensity method desc".split(), """
karahi|Chicken Karahi|Pakistani|0|3|3|1|3|4|4|wok fried|tomato ginger green chilli aromatic spicy chicken
kebab|Beef Kebab|Pakistani|0|4|1|0|3|3|4|grilled|smoky minced beef cumin coriander herbs savory
tikka|Chicken Tikka|Pakistani|0|2|2|1|3|3|3|tandoor|yogurt marinated smoky chicken lemon spice
biryani|Biryani|Pakistani|0|3|2|1|3|4|4|steamed|fragrant rice saffron meat fried onion warm spice
grill|Grilled Meat|International|0|4|1|0|3|1|4|grilled|charred smoky lamb savory rich
seafood|Seafood|International|0|1|2|1|3|0|2|steamed|delicate fish prawn lemon citrus fresh saline
pasta|Tomato Pasta|Italian|1|2|4|1|2|1|3|simmered|tomato basil garlic olive herbs
steak|Grilled Steak|International|0|5|0|0|3|0|5|grilled|beef charred rich black pepper savory
cheese|Cheese Board|French|1|5|2|1|4|0|3|none|creamy nutty salty aged
dessert|Fruit Dessert|French|1|3|2|5|0|0|3|baked|sweet berry peach honey vanilla pastry
""")

# tier: 1 budget, 2 mid, 3 premium (a category, not a real price)
WINES = rows("name style acid tannin body sweet alcohol fruit oak tier desc".split(), """
cab|Cabernet Sauvignon|red|3|5|5|0|4|3|4|3|bold blackcurrant cedar pepper pairs rich charred beef
syrah|Syrah|red|3|4|5|0|4|4|3|2|dark berry black pepper smoky savory grilled meat
merlot|Merlot|red|3|3|3|0|3|4|2|1|soft plum cherry herbs savory
pinot|Pinot Noir|red|4|2|2|0|3|4|2|3|light cherry earthy herbs chicken saffron
chard|Chardonnay|white|3|0|4|0|4|3|4|2|creamy apple vanilla butter rich chicken prawn
sauvb|Sauvignon Blanc|white|5|0|2|0|2|3|0|1|crisp citrus herbs fresh lemon fish
riesling|Off-Dry Riesling|white|5|0|2|2|1|5|0|2|peach lime honey aromatic spice ginger
gewurz|Gewurztraminer|white|2|0|3|2|3|5|0|2|lychee rose aromatic ginger warm spice
rose|Dry Rose|rosé|4|1|2|1|2|4|0|1|strawberry fresh tomato smoky chicken
brut|Brut Sparkling|sparkling|5|0|2|1|2|2|1|3|crisp bubbles salty fried seafood nutty
moscato|Moscato|sweet|3|0|1|5|0|5|0|1|sweet peach honey berry pastry dessert
""")

# Enrich the starter wines with Kaggle data, if prepare_data.py has been run.
DATA = Path(__file__).with_name("wine_data.json")
if DATA.exists():
    for wid, extra in json.loads(DATA.read_text(encoding="utf-8")).items():
        words = extra.pop("keywords")
        WINES[wid].update(extra, desc=f"{WINES[wid]['desc']} {words}")

def rules(f, w):
    """Return (0-100 rule score, reasons). A heuristic index, NOT a probability or expert rating."""
    s, why = 70 - 8 * abs(w["body"] - f["intensity"]), []
    if abs(w["body"] - f["intensity"]) <= 1: why.append("body matches the weight of the dish")
    if (f["fat"] >= 3 or f["acid"] >= 3) and w["acid"] >= 3:
        s += 10; why.append("acidity cuts fat and keeps pace with tangy flavours")
    if f["fat"] >= 4 and f["spice"] <= 1 and w["tannin"] >= 3:
        s += 4 * (w["tannin"] - 1); why.append("tannins are softened by protein and fat")
    if f["intensity"] <= 2: s -= 9 * w["tannin"]          # tannin overwhelms delicate fish
    if f["spice"] >= 3:                                   # alcohol and tannin amplify chilli heat
        s -= 4 * w["tannin"] + 4 * max(0, w["alcohol"] - 2)
        if w["sweet"] in (1, 2, 3): s += 12; why.append("gentle sweetness calms the chilli heat")
        elif w["alcohol"] <= 2: why.append("modest alcohol avoids amplifying heat")
    if f["sweet"] > w["sweet"] + 1: s -= 12 * (f["sweet"] - w["sweet"])
    elif f["sweet"] >= 4: s += 20; why.append("the wine is as sweet as the dessert")
    if f["salt"] >= 4 and (w["sweet"] >= 2 or w["acid"] >= 4):
        s += 8; why.append("acid or sweetness contrasts the salt")
    if f["method"] == "grilled" and f["fat"] >= 4 and w["tannin"] == 0: s -= 15   # too soft for charred meat
    if f["spice"] >= 3 and w["oak"] >= 4: s -= 10          # heavy oak clashes with chilli
    return max(0, min(100, s)), why

def similarity(query, docs):
    """TF-IDF cosine, scaled so the closest candidate is 1. Measures shared words only."""
    m = TfidfVectorizer(stop_words="english").fit_transform([query] + docs)
    sims = cosine_similarity(m[0:1], m[1:])[0]
    top = sims.max() or 1
    return [float(x / top) for x in sims]

def pref_score(item, prefs, is_wine):
    checks = []
    if is_wine:
        if prefs.get("style"): checks.append(item["style"] == prefs["style"])
        if prefs.get("budget"): checks.append(item["tier"] <= prefs["budget"])
    else:
        if prefs.get("cuisine"): checks.append(item["cuisine"] == prefs["cuisine"])
        if prefs.get("vegetarian"): checks.append(bool(item["veg"]))
    if prefs.get("flavour"): checks.append(prefs["flavour"] in item["desc"].split())
    return sum(checks) / len(checks) if checks else None

def recommend(direction, item_id, prefs=None, feedback=None):
    prefs, feedback = prefs or {}, feedback or {}
    to_wine = direction == "food"
    source, targets = (FOODS, WINES) if to_wine else (WINES, FOODS)
    if item_id not in source: raise KeyError(item_id)
    src, items = source[item_id], list(targets.values())
    if not to_wine and prefs.get("vegetarian"):
        items = [i for i in items if i["veg"]]            # hard dietary filter
    out = []
    for item, sim in zip(items, similarity(src["desc"], [i["desc"] for i in items])):
        f, w = (src, item) if to_wine else (item, src)
        rule, why = rules(f, w)
        score = 0.8 * rule + 0.2 * 100 * sim
        p = pref_score(item, prefs, to_wine)
        if p is not None: score = 0.7 * score + 0.3 * 100 * p
        # Session feedback only re-ranks. Nothing is retrained.
        score += feedback.get(f"{f['id']}|{w['id']}", 0)
        out.append({**item, "score": round(max(0, min(100, score))), "rule_score": rule,
                    "similarity": round(sim, 2), "reasons": why or ["no strong pairing rule applies"]})
    return sorted(out, key=lambda r: -r["score"])[:5]
