import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(
    page_title="Nordeus Victory Assistant",
    page_icon="⚽",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700;800&family=Barlow:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Barlow', sans-serif;
    background-color: #0f0f0f;
    color: #f0f0f0;
}

.stApp {
    background-color: #0f0f0f;
}

h1, h2, h3 {
    font-family: 'Barlow Condensed', sans-serif;
    letter-spacing: 0.03em;
}

.title-block {
    background: linear-gradient(135deg, #FF5C00 0%, #FF8C00 100%);
    padding: 2rem 2rem 1.5rem 2rem;
    border-radius: 4px;
    margin-bottom: 2rem;
}

.title-block h1 {
    color: #ffffff;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.title-block p {
    color: rgba(255,255,255,0.85);
    margin: 0.4rem 0 0 0;
    font-size: 1rem;
    font-weight: 500;
}

.prob-block {
    border: 2px solid #FF5C00;
    border-radius: 4px;
    padding: 1.5rem 2rem;
    text-align: center;
    margin-bottom: 1.5rem;
    background: #1a1a1a;
}

.prob-number {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 4rem;
    font-weight: 800;
    color: #FF5C00;
    line-height: 1;
}

.prob-label {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #888;
    margin-top: 0.3rem;
}

.verdict-favorit {
    background: #1a2e1a;
    border-left: 4px solid #4caf50;
    padding: 1rem 1.5rem;
    border-radius: 0 4px 4px 0;
    margin-bottom: 1.5rem;
    color: #81c784;
    font-weight: 600;
    font-size: 0.95rem;
}

.verdict-autsajder {
    background: #2e1a1a;
    border-left: 4px solid #f44336;
    padding: 1rem 1.5rem;
    border-radius: 0 4px 4px 0;
    margin-bottom: 1.5rem;
    color: #e57373;
    font-weight: 600;
    font-size: 0.95rem;
}

.verdict-neizvesan {
    background: #2e2a1a;
    border-left: 4px solid #FF8C00;
    padding: 1rem 1.5rem;
    border-radius: 0 4px 4px 0;
    margin-bottom: 1.5rem;
    color: #FFB74D;
    font-weight: 600;
    font-size: 0.95rem;
}

.section-label {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #FF5C00;
    margin-bottom: 0.8rem;
    margin-top: 2rem;
    border-bottom: 1px solid #2a2a2a;
    padding-bottom: 0.4rem;
}

.upozorenje {
    background: #1e1e1e;
    border: 1px solid #333;
    border-radius: 4px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.7rem;
    font-size: 0.92rem;
    line-height: 1.5;
}

.upozorenje-naslov {
    font-weight: 700;
    color: #FF8C00;
    margin-bottom: 0.2rem;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.upozorenje-tekst {
    color: #ccc;
}

.divider {
    border: none;
    border-top: 1px solid #222;
    margin: 1.5rem 0;
}

/* Streamlit overrides */
.stSelectbox label, .stSlider label {
    color: #aaa !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.stSlider .stSlider > div {
    color: #FF5C00;
}

div[data-testid="stMetricValue"] {
    color: #FF5C00;
    font-family: 'Barlow Condensed', sans-serif;
}

.stSelectbox > div > div {
    background-color: #1a1a1a;
    border: 1px solid #333;
    color: #f0f0f0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    model = joblib.load('../models/final_model.joblib')
    scaler = joblib.load('../models/robust_scaler.joblib')
    return model, scaler

@st.cache_data
def load_data():
    X_test = pd.read_csv('../data/X_test_final.csv')
    clan_matches = pd.read_csv('../data/clan_matches_test.csv')
    member_stats = pd.read_csv('../data/member_stats_test.csv')
    return X_test, clan_matches, member_stats

model, scaler = load_assets()
X_test, clan_matches_test, member_stats_test = load_data()

st.markdown("""
<div class="title-block">
    <h1>🏆 Victory Assistant</h1>
    <p>Analiziraj šansu svoje asocijacije.</p>
</div>
""", unsafe_allow_html=True)


st.markdown('<div class="section-label">Odabir meča</div>', unsafe_allow_html=True)
match_idx = st.selectbox("Meč za analizu:", X_test.index, label_visibility="collapsed")

match_row = X_test.loc[[match_idx]].copy()
association_id = clan_matches_test.loc[match_idx, 'clan_1_id']

st.markdown('<div class="section-label">Simulator pripreme</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    bonus_boost = st.slider(
        "Trening bonus",
        min_value=0, max_value=10, value=0, step=1,
        help="Povećanje prosečnog trening bonusa cele asocijacije pre meča"
    )

with col2:
    stars_max_boost = st.slider(
        "Jačina nosioca igre",
        min_value=-5.0, max_value=5.0, value=0.0, step=0.5,
        help="Razlika u prosečnom kvalitetu tima između tvog najboljeg i najboljeg protivničkog menadžera. Pozitivna vrednost znači da imaš prednost. (delta_avg_stars_top_11_players_max)"
    )

with col3:
    stars_std_boost = st.slider(
        "Homogenost asocijacije",
        min_value=-5.0, max_value=5.0, value=0.0, step=0.5,
        help="Razlika u ujednačenosti timova između dve asocijacije. Ako su tvoji menadžeri neujednačeni po kvalitetu, protivnik može iskoristiti slabije menadžere za lake bodove. (delta_avg_stars_top_11_players_std)"
    )

# primena simulacije
match_row['delta_avg_training_bonus_mean'] += bonus_boost
match_row['delta_avg_stars_top_11_players_max'] += stars_max_boost
match_row['delta_avg_stars_top_11_players_std'] += stars_std_boost

# Predikcija
match_scaled = scaler.transform(match_row)
prob_win = model.predict_proba(match_scaled)[0][0]

# rezultat
st.markdown('<div class="section-label">Prognoza</div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="prob-block">
    <div class="prob-number">{prob_win:.1%}</div>
    <div class="prob-label">Šansa za pobedu · {association_id}</div>
</div>
""", unsafe_allow_html=True)

if prob_win > 0.55:
    st.markdown('<div class="verdict-favorit">✓ ZAKLJUČAK: Vaša asocijacija ulazi u meč kao favorit. Održavajte trening bonuse na maksimumu za sigurnu pobedu.</div>', unsafe_allow_html=True)
elif prob_win < 0.45:
    st.markdown('<div class="verdict-autsajder">✗ ZAKLJUČAK: Protivnik ulazi u ovaj meč kao favorit na papiru. Da biste pobedili, timski bonusi moraju biti na maksimumu i svaki menadžer mora taktički nadmudriti svog rivala.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="verdict-neizvesan">~ ZAKLJUČAK: Očekuje se veoma neizvestan meč! Šanse su gotovo izjednačene, pa će sitan detalj odlučiti pobednika.</div>', unsafe_allow_html=True)

# taktički izveštaj
st.markdown('<div class="section-label">Taktički izveštaj</div>', unsafe_allow_html=True)

has_warning = False

if match_row['delta_avg_training_bonus_mean'].values[0] < 0:
    has_warning = True

    association_members = member_stats_test[member_stats_test['clan_id'] == association_id]
    current_avg_bonus = association_members['avg_training_bonus'].mean()
    underperforming = association_members[
        association_members['avg_training_bonus'] < current_avg_bonus
    ]['user_id'].tolist()

    savet = ""
    if underperforming:
        savet = f"Menadžeri {underperforming} moraju odraditi treninge i podići timske bonuse do početka mečeva."

    st.markdown(f"""
    <div class="upozorenje">
        <div class="upozorenje-naslov">⚠ Nedovoljan trening bonus</div>
        <div class="upozorenje-tekst">Protivnik je trenutno bolje pripremljen. {savet}</div>
    </div>
    """, unsafe_allow_html=True)

if match_row['delta_avg_stars_top_11_players_max'].values[0] < 0:
    has_warning = True
    st.markdown("""
    <div class="upozorenje">
        <div class="upozorenje-naslov">⚠ Protivnik ima najjačeg pojedinca</div>
        <div class="upozorenje-tekst">Protivnička asocijacija ima individualno najjačeg menadžera na turniru. Vaš menadžer mora odigrati bez greške kako bi parirao najjačem protivniku.</div>
    </div>
    """, unsafe_allow_html=True)

if match_row['delta_avg_stars_top_11_players_std'].values[0] > 0:
    has_warning = True
    st.markdown("""
    <div class="upozorenje">
        <div class="upozorenje-naslov">⚠ Nehomogen tim</div>
        <div class="upozorenje-tekst">Primetna je velika razlika u snazi timova unutar vaše asocijacije. Protivnik može iskoristiti vaše slabije rangirane menadžere za lake bodove. Pomozite im oko postavke formacije i pružite podršku u mečevima.</div>
    </div>
    """, unsafe_allow_html=True)

if not has_warning:
    st.markdown("""
    <div class="upozorenje">
        <div class="upozorenje-naslov">✓ Sve je u redu</div>
        <div class="upozorenje-tekst">Nema uočenih slabosti. Fokusirajte se na detalje i odigrajte meč bez grešaka.</div>
    </div>
    """, unsafe_allow_html=True)