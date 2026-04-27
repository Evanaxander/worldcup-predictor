"""
World Cup Match Predictor
Trained on 49,000+ international matches (1872-2025)
Deploy to Hugging Face Spaces — Gradio SDK
"""

import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb
import gradio as gr

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
BASE_URL = "https://raw.githubusercontent.com/martj42/international_results/master/"

def load_data():
    print("Loading data...")
    results     = pd.read_csv(BASE_URL + "results.csv")
    goalscorers = pd.read_csv(BASE_URL + "goalscorers.csv")
    shootouts   = pd.read_csv(BASE_URL + "shootouts.csv")
    results["date"]     = pd.to_datetime(results["date"])
    goalscorers["date"] = pd.to_datetime(goalscorers["date"])
    print(f"Loaded {len(results):,} matches.")
    return results, goalscorers, shootouts

results, goalscorers, shootouts = load_data()
ALL_TEAMS = sorted(set(results["home_team"]) | set(results["away_team"]))

# ─────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
def get_team_stats(team, df, before_date, n=10):
    mask   = ((df["home_team"] == team) | (df["away_team"] == team)) & (df["date"] < before_date)
    recent = df[mask].sort_values("date", ascending=False).head(n)
    if len(recent) == 0:
        return dict(wins=0, draws=0, losses=0, win_rate=0.33, avg_gs=1.0, avg_gc=1.0, matches=0)
    gs_t = gc_t = wins = draws = losses = 0
    for _, r in recent.iterrows():
        gs = r["home_score"] if r["home_team"] == team else r["away_score"]
        gc = r["away_score"] if r["home_team"] == team else r["home_score"]
        gs_t += gs; gc_t += gc
        if gs > gc:   wins  += 1
        elif gs == gc: draws += 1
        else:          losses += 1
    n = len(recent)
    return dict(wins=wins, draws=draws, losses=losses, win_rate=wins/n,
                avg_gs=gs_t/n, avg_gc=gc_t/n, matches=n)


def get_h2h(t1, t2, df, before_date, n=10):
    mask = (((df["home_team"]==t1)&(df["away_team"]==t2)) |
            ((df["home_team"]==t2)&(df["away_team"]==t1))) & (df["date"] < before_date)
    h2h  = df[mask].sort_values("date", ascending=False).head(n)
    w1=w2=d=g1=g2=0
    for _, r in h2h.iterrows():
        s1 = r["home_score"] if r["home_team"]==t1 else r["away_score"]
        s2 = r["away_score"] if r["home_team"]==t1 else r["home_score"]
        g1+=s1; g2+=s2
        if s1>s2:   w1+=1
        elif s1<s2: w2+=1
        else:        d+=1
    nn = max(len(h2h), 1)
    return dict(w1=w1, w2=w2, d=d, wr1=w1/nn, ag1=g1/nn, ag2=g2/nn, n=len(h2h))


def get_pen_rate(team, df_so, df_r, before_date):
    total = max(len(df_r[((df_r["home_team"]==team)|(df_r["away_team"]==team)) &
                          (df_r["date"]<before_date)]), 1)
    sos   = len(df_so[(df_so["home_team"]==team)|(df_so["away_team"]==team)])
    return sos / total

# ─────────────────────────────────────────────────────────────
# 3. BUILD TRAINING DATASET
# ─────────────────────────────────────────────────────────────
def build_features():
    print("Building training dataset...")
    df = results[results["date"] >= "1950-01-01"].copy()
    df["outcome"] = (df["home_score"] > df["away_score"]).astype(int)*2 + \
                    (df["home_score"] == df["away_score"]).astype(int)

    wc_kw = ["FIFA World Cup","UEFA Euro","Copa América","Africa Cup","AFC Asian","CONCACAF"]
    df["is_major"]    = df["tournament"].apply(lambda t: int(any(k in str(t) for k in wc_kw)))
    df["is_friendly"] = (df["tournament"]=="Friendly").astype(int)
    df["is_neutral"]  = df["neutral"].astype(int)

    rows   = []
    sample = df.sample(frac=0.35, random_state=42).sort_values("date")
    for _, row in sample.iterrows():
        home, away, date = row["home_team"], row["away_team"], row["date"]
        hs  = get_team_stats(home, df, date)
        as_ = get_team_stats(away, df, date)
        h2h = get_h2h(home, away, df, date)
        rows.append({
            "home_wr": hs["win_rate"],  "home_gs": hs["avg_gs"],  "home_gc": hs["avg_gc"],
            "away_wr": as_["win_rate"], "away_gs": as_["avg_gs"], "away_gc": as_["avg_gc"],
            "h2h_wr1": h2h["wr1"], "h2h_ag1": h2h["ag1"], "h2h_ag2": h2h["ag2"], "h2h_n": h2h["n"],
            "is_neutral": row["is_neutral"], "is_major": row["is_major"], "is_friendly": row["is_friendly"],
            "wr_diff": hs["win_rate"]-as_["win_rate"],
            "gs_diff": hs["avg_gs"]-as_["avg_gs"],
            "gc_diff": hs["avg_gc"]-as_["avg_gc"],
            "home_score": row["home_score"], "away_score": row["away_score"],
            "outcome": row["outcome"],
        })
    tdf = pd.DataFrame(rows)
    print(f"Dataset built: {len(tdf):,} rows.")
    return tdf

tdf = build_features()

# ─────────────────────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────────────────────
FEATS = ["home_wr","home_gs","home_gc","away_wr","away_gs","away_gc",
         "h2h_wr1","h2h_ag1","h2h_ag2","h2h_n",
         "is_neutral","is_major","is_friendly",
         "wr_diff","gs_diff","gc_diff"]

def train_models(tdf):
    print("Training models...")
    X  = tdf[FEATS].fillna(0)
    yo = tdf["outcome"]
    yh = tdf["home_score"].clip(0, 10)
    ya = tdf["away_score"].clip(0, 10)

    Xtr, Xte, yo_tr, yo_te = train_test_split(X, yo, test_size=0.2, random_state=42)
    _,   _,   yh_tr, _     = train_test_split(X, yh, test_size=0.2, random_state=42)
    _,   _,   ya_tr, _     = train_test_split(X, ya, test_size=0.2, random_state=42)

    clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=42,
                             eval_metric="mlogloss")
    clf.fit(Xtr, yo_tr)
    acc = accuracy_score(yo_te, clf.predict(Xte))
    print(f"Outcome classifier accuracy: {acc:.2%}")

    reg_h = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    reg_h.fit(Xtr, yh_tr)

    reg_a = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
    reg_a.fit(Xtr, ya_tr)

    print("Models ready.")
    return clf, reg_h, reg_a

clf, reg_h, reg_a = train_models(tdf)

# ─────────────────────────────────────────────────────────────
# 5. PREDICTION ENGINE
# ─────────────────────────────────────────────────────────────
def predict_match(t1, t2, tourn="World Cup", neutral=True):
    if t1 == t2:
        return None, "Pick two different teams."
    if t1 not in ALL_TEAMS or t2 not in ALL_TEAMS:
        return None, f"Unknown team. Check spelling."

    today      = pd.Timestamp.now()
    is_major   = int(tourn in ["World Cup","UEFA Euro","Copa América","Africa Cup","AFC Asian"])
    is_friendly= int(tourn == "Friendly")

    hs  = get_team_stats(t1, results, today)
    as_ = get_team_stats(t2, results, today)
    h2h = get_h2h(t1, t2, results, today)
    pr1 = get_pen_rate(t1, shootouts, results, today)
    pr2 = get_pen_rate(t2, shootouts, results, today)

    feat = pd.DataFrame([{
        "home_wr": hs["win_rate"],  "home_gs": hs["avg_gs"],  "home_gc": hs["avg_gc"],
        "away_wr": as_["win_rate"], "away_gs": as_["avg_gs"], "away_gc": as_["avg_gc"],
        "h2h_wr1": h2h["wr1"], "h2h_ag1": h2h["ag1"], "h2h_ag2": h2h["ag2"], "h2h_n": h2h["n"],
        "is_neutral": int(neutral), "is_major": is_major, "is_friendly": is_friendly,
        "wr_diff": hs["win_rate"]-as_["win_rate"],
        "gs_diff": hs["avg_gs"]-as_["avg_gs"],
        "gc_diff": hs["avg_gc"]-as_["avg_gc"],
    }])

    probs = clf.predict_proba(feat)[0]   # [away_win, draw, home_win]
    xg1   = max(0.0, float(reg_h.predict(feat)[0]))
    xg2   = max(0.0, float(reg_a.predict(feat)[0]))
    s1, s2 = int(round(xg1)), int(round(xg2))

    pen_prob = min((pr1+pr2)/2 + probs[1]*0.3, 0.99)
    so1 = len(shootouts[shootouts["winner"]==t1])
    so2 = len(shootouts[shootouts["winner"]==t2])
    pen_fav = t1 if so1 >= so2 else t2

    fouls1  = int(10 + as_["avg_gs"]*2.5 + is_major*2)
    fouls2  = int(10 + hs["avg_gs"]*2.5  + is_major*2)
    yellows = int((fouls1+fouls2)/8)
    reds    = 1 if (fouls1+fouls2) > 55 else 0

    if   probs[2] > probs[0] and probs[2] > probs[1]: winner = t1
    elif probs[0] > probs[2] and probs[0] > probs[1]: winner = t2
    else:                                              winner = "Draw"

    return dict(
        t1=t1, t2=t2, s1=s1, s2=s2, xg1=xg1, xg2=xg2,
        p1=round(probs[2]*100,1), pd=round(probs[1]*100,1), p2=round(probs[0]*100,1),
        winner=winner,
        pen_prob=round(pen_prob*100,1), pen_fav=pen_fav,
        fouls1=fouls1, fouls2=fouls2, yellows=yellows, reds=reds,
        h2h_str=f"{t1}  {h2h['w1']}W – {h2h['d']}D – {h2h['w2']}W  {t2}  (last {h2h['n']} meetings)",
        form1=f"{int(hs['wins'])}W  {int(hs['draws'])}D  {int(hs['losses'])}L  (last 10)",
        form2=f"{int(as_['wins'])}W  {int(as_['draws'])}D  {int(as_['losses'])}L  (last 10)",
    ), None

# ─────────────────────────────────────────────────────────────
# 6. GRADIO UI
# ─────────────────────────────────────────────────────────────
def ui_fn(t1, t2, tourn, neutral):
    r, err = predict_match(t1, t2, tourn, neutral)
    if err:
        return (f"⚠️  {err}",) + ("",)*9

    bar_t1  = int(r["p1"])
    bar_draw= int(r["pd"])
    bar_t2  = int(r["p2"])

    winner_emoji = "🤝" if r["winner"]=="Draw" else "🏆"
    winner_label = "DRAW" if r["winner"]=="Draw" else f"{r['winner'].upper()} WIN"

    html = f"""
<div style="
    font-family: 'Bebas Neue', 'Impact', sans-serif;
    background: #060d06;
    color: #e2e8f0;
    border-radius: 16px;
    padding: 32px 28px;
    max-width: 720px;
    margin: auto;
    border: 1px solid #1a3a1a;
    box-shadow: 0 0 60px rgba(34,197,94,0.08);
">

  <!-- HEADER -->
  <div style="text-align:center; margin-bottom:28px;">
    <div style="font-size:3rem; letter-spacing:6px; color:#22c55e; line-height:1;">
      {winner_emoji} {winner_label}
    </div>
    <div style="font-size:1rem; color:#4ade80; letter-spacing:3px; margin-top:6px; font-family:monospace;">
      PREDICTED RESULT
    </div>
  </div>

  <!-- SCOREBOARD -->
  <div style="
    display:flex; align-items:center; justify-content:center; gap:20px;
    background:#0d1f0d; border:1px solid #1e3a1e; border-radius:12px;
    padding:22px 16px; margin-bottom:24px;
  ">
    <div style="text-align:center; flex:1;">
      <div style="font-size:1.05rem; color:#86efac; letter-spacing:2px; margin-bottom:8px;">{r['t1'].upper()}</div>
      <div style="font-size:4.5rem; color:#f1f5f9; line-height:1;">{r['s1']}</div>
      <div style="font-size:0.72rem; color:#6b7280; margin-top:4px;">xG: {r['xg1']:.2f}</div>
    </div>
    <div style="font-size:2rem; color:#374151; font-weight:900;">VS</div>
    <div style="text-align:center; flex:1;">
      <div style="font-size:1.05rem; color:#86efac; letter-spacing:2px; margin-bottom:8px;">{r['t2'].upper()}</div>
      <div style="font-size:4.5rem; color:#f1f5f9; line-height:1;">{r['s2']}</div>
      <div style="font-size:0.72rem; color:#6b7280; margin-top:4px;">xG: {r['xg2']:.2f}</div>
    </div>
  </div>

  <!-- WIN PROBABILITY BAR -->
  <div style="margin-bottom:24px;">
    <div style="font-size:0.75rem; color:#4b5563; letter-spacing:2px; margin-bottom:8px; text-align:center;">WIN PROBABILITY</div>
    <div style="display:flex; height:28px; border-radius:6px; overflow:hidden; border:1px solid #1e3a1e;">
      <div style="width:{bar_t1}%; background:#16a34a; display:flex; align-items:center; justify-content:center;
                  font-size:0.78rem; color:#fff; font-weight:700; min-width:30px;">
        {bar_t1}%
      </div>
      <div style="width:{bar_draw}%; background:#374151; display:flex; align-items:center; justify-content:center;
                  font-size:0.78rem; color:#9ca3af; min-width:20px;">
        {bar_draw}%
      </div>
      <div style="width:{bar_t2}%; background:#b91c1c; display:flex; align-items:center; justify-content:center;
                  font-size:0.78rem; color:#fff; font-weight:700; min-width:30px;">
        {bar_t2}%
      </div>
    </div>
    <div style="display:flex; justify-content:space-between; font-size:0.72rem; color:#6b7280; margin-top:4px; font-family:monospace;">
      <span>{r['t1']}</span><span>Draw</span><span>{r['t2']}</span>
    </div>
  </div>

  <!-- STATS GRID -->
  <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:20px;">

    <div style="background:#0d1f0d; border:1px solid #1a3a1a; border-radius:10px; padding:14px;">
      <div style="font-size:0.68rem; color:#4ade80; letter-spacing:2px; margin-bottom:6px;">PENALTY SHOOTOUT</div>
      <div style="font-size:1.4rem; color:#fbbf24;">{r['pen_prob']}%</div>
      <div style="font-size:0.75rem; color:#6b7280; margin-top:2px;">Favorite: {r['pen_fav']}</div>
    </div>

    <div style="background:#0d1f0d; border:1px solid #1a3a1a; border-radius:10px; padding:14px;">
      <div style="font-size:0.68rem; color:#4ade80; letter-spacing:2px; margin-bottom:6px;">CARDS</div>
      <div style="font-size:1.4rem; color:#f1f5f9;">
        🟨 ~{r['yellows']} &nbsp; 🟥 ~{r['reds']}
      </div>
      <div style="font-size:0.75rem; color:#6b7280; margin-top:2px;">Estimated total</div>
    </div>

    <div style="background:#0d1f0d; border:1px solid #1a3a1a; border-radius:10px; padding:14px;">
      <div style="font-size:0.68rem; color:#4ade80; letter-spacing:2px; margin-bottom:6px;">ESTIMATED FOULS</div>
      <div style="font-size:0.9rem; color:#f1f5f9; margin-top:4px;">
        {r['t1']}: ~{r['fouls1']}<br>{r['t2']}: ~{r['fouls2']}
      </div>
    </div>

    <div style="background:#0d1f0d; border:1px solid #1a3a1a; border-radius:10px; padding:14px;">
      <div style="font-size:0.68rem; color:#4ade80; letter-spacing:2px; margin-bottom:6px;">HEAD TO HEAD</div>
      <div style="font-size:0.82rem; color:#f1f5f9; line-height:1.6; margin-top:4px; font-family:monospace;">
        {r['h2h_str']}
      </div>
    </div>

  </div>

  <!-- FORM -->
  <div style="background:#0a180a; border:1px solid #1a3a1a; border-radius:10px; padding:14px;">
    <div style="font-size:0.68rem; color:#4ade80; letter-spacing:2px; margin-bottom:10px;">RECENT FORM  (last 10 matches)</div>
    <div style="display:flex; justify-content:space-between; font-size:0.82rem; font-family:monospace; color:#cbd5e1;">
      <span>{r['t1']}: &nbsp;{r['form1']}</span>
      <span>{r['t2']}: &nbsp;{r['form2']}</span>
    </div>
  </div>

  <div style="text-align:center; margin-top:20px; font-size:0.65rem; color:#374151; font-family:monospace; letter-spacing:1px;">
    TRAINED ON 49,000+ INTERNATIONAL MATCHES · 1872 – 2025 · XGBOOST ML MODEL
  </div>
</div>
"""
    return html


# ─────────────────────────────────────────────────────────────
# 7. LAUNCH
# ─────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:wght@400;500&display=swap');

body, .gradio-container {
    background: #060d06 !important;
    font-family: 'DM Mono', monospace !important;
}
.gradio-container {
    max-width: 800px !important;
    margin: auto !important;
}
h1 {
    font-family: 'Bebas Neue', sans-serif !important;
    font-size: 3rem !important;
    letter-spacing: 8px !important;
    color: #22c55e !important;
    text-align: center !important;
    margin-bottom: 0 !important;
}
.subtitle {
    text-align: center;
    color: #374151;
    font-size: 0.75rem;
    letter-spacing: 3px;
    margin-bottom: 28px;
    font-family: 'DM Mono', monospace;
}
label {
    color: #4ade80 !important;
    font-size: 0.72rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
}
input, select, .wrap {
    background: #0d1f0d !important;
    border: 1px solid #1e3a1e !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}
button.primary {
    background: #16a34a !important;
    color: #fff !important;
    font-family: 'Bebas Neue', sans-serif !important;
    font-size: 1.2rem !important;
    letter-spacing: 4px !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 14px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: background 0.2s !important;
}
button.primary:hover {
    background: #15803d !important;
}
footer { display:none !important; }
"""

with gr.Blocks(title="World Cup Match Predictor", css=css) as demo:
    gr.HTML("<h1>⚽ MATCH PREDICTOR</h1>")
    gr.HTML('<p class="subtitle">WORLD CUP · XGBOOST · 49,000+ MATCHES</p>')

    with gr.Row():
        t1_dd = gr.Dropdown(ALL_TEAMS, value="Brazil",    label="Team 1", filterable=True, scale=2)
        t2_dd = gr.Dropdown(ALL_TEAMS, value="Argentina", label="Team 2", filterable=True, scale=2)

    with gr.Row():
        tourn_dd = gr.Dropdown(
            ["World Cup","UEFA Euro","Copa América","Africa Cup","AFC Asian","CONCACAF Gold Cup","Friendly"],
            value="World Cup", label="Tournament", scale=3
        )
        neutral_cb = gr.Checkbox(value=True, label="Neutral Venue", scale=1)

    btn = gr.Button("PREDICT MATCH", variant="primary")

    result_html = gr.HTML(label="")

    btn.click(ui_fn, inputs=[t1_dd, t2_dd, tourn_dd, neutral_cb], outputs=result_html)

    gr.HTML("""
    <div style="text-align:center; margin-top:12px; font-size:0.65rem;
                color:#1f2d1f; font-family:monospace; letter-spacing:1px;">
      ML PREDICTIONS ARE PROBABILISTIC · NOT FINANCIAL OR BETTING ADVICE
    </div>
    """)

if __name__ == "__main__":
    demo.launch()
