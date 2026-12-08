import streamlit as st
import requests
import random
import base64
from io import BytesIO
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Draw, AllChem, rdMolDescriptors
import py3Dmol
import stmol
from streamlit_ketcher import st_ketcher
import pandas as pd
import streamlit.components.v1 as components

# =========================================================
#  TEAM MISSION DATA (with hints + goal_short + theme color)
# =========================================================
TEAM_MISSIONS = {
    "Team A": {
        "division": "Neurology Division",
        "smiles": "C1=CC(=C(C=C1CCN)O)O",
        "real_name": "Dopamine",
        "flaw": "Too water-soluble (polar) to cross the Blood-Brain Barrier passively.",
        "goal_text": "Increase LogP by at least +0.60 AND lower TPSA below 60 Å² (keep 0 Lipinski violations).",
        "goal_short": "LogP Δ ≥ +0.60 · TPSA < 60 · 0 Lipinski violations",
        "check_func": lambda base, curr, pass_lip: (
            (curr["LogP (cLogP)"] - base["LogP (cLogP)"]) >= 0.60
            and curr["TPSA"] < 60 and pass_lip
        ),
        "role": "Key brain neurotransmitter controlling movement, motivation, and reward.",
        "hint": (
            "Your LogP is too low (0.6) because of the two **-OH groups** on the ring — "
            "they're very water-loving. **Try replacing one -OH with -OCH₃ (methoxy)** "
            "or **removing one -OH entirely**. Both make the molecule greasier (LogP ↑) "
            "and less polar (TPSA ↓). Don't add any new N or O atoms — that would raise TPSA."
        ),
        "color": "#6a5acd",
    },
    "Team B": {
        "division": "Pain & Inflammation Division",
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "real_name": "Aspirin",
        "flaw": "Structure is completely flat (Fraction Csp³ = 0.11), limiting how well it fits 3D enzyme pockets.",
        "goal_text": "Add saturated carbons or rings to raise Fraction Csp³ above 0.25 (keep 0 Lipinski violations).",
        "goal_short": "Fraction Csp³ > 0.25 · 0 Lipinski violations",
        "check_func": lambda base, curr, pass_lip: (curr["Fraction Csp3"] > 0.25 and pass_lip),
        "role": "Widely used anti-inflammatory and blood-thinning medication.",
        "hint": (
            "Your Fraction Csp³ is too low (0.11) because almost every carbon is in a flat "
            "aromatic ring or a C=O. **Try adding a saturated ring (e.g., a cyclohexane)** "
            "or **a -CH₂-CH₂- chain** somewhere off the ring. Saturated carbons are 3D, "
            "so they raise Csp³ without changing LogP much."
        ),
        "color": "#ff6b35",
    },
    "Team C": {
        "division": "CNS Stimulant Division",
        "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "real_name": "Caffeine",
        "flaw": "Has 0 Hydrogen Bond Donors, which limits how tightly it anchors to target receptors.",
        "goal_text": "Modify the structure to add at least 2 H-Bond Donors while keeping Molecular Weight under 260 Da.",
        "goal_short": "H-bond donors ≥ 2 · MW < 260 · 0 Lipinski violations",
        "check_func": lambda base, curr, pass_lip: (
            curr["H‑bond Donors"] >= 2 and curr["Molecular Weight"] < 260 and pass_lip
        ),
        "role": "Central nervous system stimulant that blocks adenosine sleep receptors.",
        "hint": (
            "Your molecule has **zero H-bond donors** — there are no -OH or -NH groups. "
            "**Try adding a single -OH or -NH₂ group** to one of the ring carbons. "
            "One -OH gives you 1 donor; two gives you 2 (your target). "
            "But keep MW under 260 — you only have ~26 Da of room, so add small groups."
        ),
        "color": "#00b894",
    },
    "Team D": {
        "division": "Analgesics Division",
        "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "real_name": "Ibuprofen",
        "flaw": "Too greasy (LogP > 3.5), making it dissolve poorly in water and bloodstream plasma.",
        "goal_text": "Add polar atoms (-OH, -NH2, or =O) to lower LogP below 2.50 while keeping TPSA ≤ 90 Å².",
        "goal_short": "LogP < 2.50 · TPSA ≤ 90 · 0 Lipinski violations",
        "check_func": lambda base, curr, pass_lip: (
            curr["LogP (cLogP)"] < 2.50 and curr["TPSA"] <= 90 and pass_lip
        ),
        "role": "Non-steroidal anti-inflammatory drug (NSAID) used for pain and fever.",
        "hint": (
            "Your LogP is too high (> 3.5) because of the **greasy isobutyl group** "
            "(the -CH₂-CH(CH₃)₂ branch) and the **benzene ring**. "
            "**Try adding a polar group like -OH or -NH₂** to the ring or the chain, "
            "or **replace one -CH₃ with -OH**. That lowers LogP and keeps TPSA under 90."
        ),
        "color": "#e74c3c",
    },
    "Team E": {
        "division": "Mood & Sleep Division",
        "smiles": "C1=CC2=C(C=C1O)NC=C2CCN",
        "real_name": "Serotonin",
        "flaw": "Breaks down too quickly in the body and struggles to cross into the brain efficiently.",
        "goal_text": "Increase Molecular Weight by +25 to +80 Da and increase Rotatable Bonds by at least +1 (keep 0 Lipinski violations).",
        "goal_short": "MW Δ +25 to +80 · Rotatable bonds Δ ≥ +1 · 0 Lipinski violations",
        "check_func": lambda base, curr, pass_lip: (
            25 <= (curr["Molecular Weight"] - base["Molecular Weight"]) <= 80
            and (curr["Rotatable Bonds"] - base["Rotatable Bonds"]) >= 1
            and pass_lip
        ),
        "role": "Neurotransmitter regulating mood, sleep cycles, and digestion.",
        "hint": (
            "Your molecule is too small and too rigid (MW 176, 1 rotatable bond). "
            "**Try adding a short -CH₂-CH₂- chain** or **a small saturated ring** "
            "somewhere on the structure. Each -CH₂- adds ~14 Da and one rotatable bond. "
            "You need +25 to +80 Da and +1 rotatable bond, so a 2–4 carbon chain works."
        ),
        "color": "#f39c12",
    },
}

# =========================================================
#  DR. MOLECULE — MASCOT SYSTEM
# =========================================================
DR_LINES = {
    # (team, level) -> message
    ("Team A", 1): "I'm Dr. Molecule! That SMILES you've got? It's hiding a secret. Sketch it, then hit Reveal. No peeking!",
    ("Team B", 1): "Heads up, Team B — your molecule is *flat as a pancake*. Sketch it first, then we'll talk about why that matters.",
    ("Team C", 1): "Team C! Your compound is a sneaky little stimulant. Draw it out — I'll wait.",
    ("Team D", 1): "Team D, your molecule is *greasy*. Literally. Sketch it and let's see what we're dealing with.",
    ("Team E", 1): "Team E! Your molecule is a mood-maker. Draw it carefully — every bond matters.",
    ("_", 1): "Pick a team in the sidebar and I'll spill the structural tea. 😎",

    ("Team A", 2): "LogP 0.6? That's *way* too watery for the brain's fat barrier. Diagnose it, then we fix it.",
    ("Team B", 2): "Fraction Csp³ 0.11? Your molecule is flatter than a pancake. Diagnose the BBB rule and let's go.",
    ("Team C", 2): "Zero H-bond donors? Your molecule has no *grip*. Figure out which property is failing, then we engineer.",
    ("Team D", 2): "LogP above 3.5? That's greasy enough to slide off a plate. Diagnose which BBB property fails.",
    ("Team E", 2): "Your molecule's too small to survive the bloodstream. Diagnose first — then we bulk it up.",
    ("_", 2): "Predict first, then diagnose. That's how real scientists work. 🔬",

    ("Team A", 3): "Two -OH groups are your enemy. Swap one for -OCH₃ and watch that LogP climb. You've got this!",
    ("Team B", 3): "You need 3D carbons. Add a saturated ring or chain — anything with single bonds. Go!",
    ("Team C", 3): "Add an -OH or -NH₂ group. Two donors is the target. But watch that MW ceiling!",
    ("Team D", 3): "Add a polar group — -OH, -NH₂, or =O — and that greasy LogP will drop. Make it happen!",
    ("Team E", 3): "Add a 2-4 carbon chain. Each -CH₂- adds 14 Da and a rotatable bond. Bulk it up!",
    ("_", 3): "Time to engineer. Open the hint if you're stuck — no shame in it. 🛠️",
}
DR_SUCCESS = {
    "Team A": "🎉 THAT'S IT! You made dopamine brain-permeable. LogP up, TPSA down — textbook medicinal chemistry!",
    "Team B": "🎉 FLAT NO MORE! Your molecule has 3D character. Enzymes are going to *love* this fit.",
    "Team C": "🎉 TWO DONORS! Your molecule finally has grip. Receptors, meet your match.",
    "Team D": "🎉 LESS GREASY! LogP under 2.50 and TPSA still ≤ 90. This is a real drug candidate now.",
    "Team E": "🎉 BULKED UP! More mass, more rotatable bonds, same Lipinski compliance. Beautiful.",
    "_": "🎉 TARGET ACHIEVED! You did real medicinal chemistry today.",
}
DR_FAIL = {
    "Team A": "Not yet — TPSA still too high or LogP not up enough. Remove another polar group!",
    "Team B": "Not yet — Csp³ still too low. Add more single-bonded carbons!",
    "Team C": "Not yet — need at least 2 donors and MW under 260. Add an -OH or -NH₂!",
    "Team D": "Not yet — LogP still too high or TPSA over 90. Add another polar group!",
    "Team E": "Not yet — need +25 to +80 Da and at least +1 rotatable bond. Add more -CH₂- units!",
    "_": "Not quite — check the target and try again. I believe in you!",
}

TEAM_COLORS = {k: v["color"] for k, v in TEAM_MISSIONS.items()}
TEAM_COLORS["_"] = "#4facfe"

def mascot_sidebar(team, level, message=None):
    """Render Dr. Molecule in the sidebar with a speech bubble."""
    color = TEAM_COLORS.get(team if team in TEAM_COLORS else "_", "#4facfe")
    if message is None:
        message = DR_LINES.get((team, level), DR_LINES.get(("_", level), "Let's do some chemistry!"))
    st.sidebar.markdown(f"""
    <div style="
        background: linear-gradient(135deg, {color}22, {color}11);
        border: 2px solid {color};
        border-radius: 16px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 0 20px {color}44;
    ">
        <div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.5rem;">
            <div style="
                font-size: 2.5rem;
                animation: float 2s ease-in-out infinite;
                filter: drop-shadow(0 4px 6px {color}66);
            ">🧪</div>
            <div>
                <div style="color: white; font-weight: bold; font-size: 1.05rem;">Dr. Molecule</div>
                <div style="color: {color}; font-size: 0.75rem;">Lab Mascot · PhD in Sass</div>
            </div>
        </div>
        <div style="
            color: white;
            font-size: 0.9rem;
            line-height: 1.4;
            border-left: 3px solid {color};
            padding-left: 0.6rem;
        ">{message}</div>
    </div>
    <style>
        @keyframes float {{
            0%, 100% {{ transform: translateY(0px); }}
            50% {{ transform: translateY(-6px); }}
        }}
    </style>
    """, unsafe_allow_html=True)

def mascot_inline(team, message, mood="neutral"):
    """Render Dr. Molecule inline in the main area."""
    color = TEAM_COLORS.get(team if team in TEAM_COLORS else "_", "#4facfe")
    mood_emoji = {"happy": "🎉", "sad": "😅", "excited": "🤩", "neutral": "🧪", "thinking": "🤔"}.get(mood, "🧪")
    st.markdown(f"""
    <div style="
        display: flex; align-items: flex-start; gap: 0.75rem;
        background: linear-gradient(135deg, {color}22, {color}08);
        border: 2px solid {color}88;
        border-radius: 14px; padding: 0.9rem 1.1rem; margin: 0.75rem 0;
    ">
        <div style="font-size: 2rem; flex-shrink: 0;">{mood_emoji}</div>
        <div>
            <div style="color: {color}; font-weight: bold; font-size: 0.9rem;">Dr. Molecule</div>
            <div style="color: white; font-size: 0.95rem; line-height: 1.4;">{message}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
#  HELPERS
# =========================================================
def mol_to_image(smiles, size=(400, 200)):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    AllChem.Compute2DCoords(mol)
    return Draw.MolToImage(mol, size=size)

def safe_image(img, caption=None):
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:
        try:
            st.image(img, caption=caption, use_column_width=True)
        except TypeError:
            st.image(img, caption=caption)

def get_molecule_name(smiles):
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{requests.utils.quote(smiles)}/property/Title/JSON"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            return r.json()['PropertyTable']['Properties'][0]['Title']
        return None
    except Exception:
        return None

def get_molecule_info(smiles):
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{requests.utils.quote(smiles)}/property/MolecularFormula,MolecularWeight,InChI,InChIKey,IUPACName/JSON"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            p = r.json()['PropertyTable']['Properties'][0]
            return {
                'formula': p.get('MolecularFormula', 'N/A'),
                'weight': p.get('MolecularWeight', 'N/A'),
                'inchi': p.get('InChI', 'N/A'),
                'inchikey': p.get('InChIKey', 'N/A'),
                'iupac': p.get('IUPACName', 'N/A'),
            }
        return None
    except Exception:
        return None

def compute_properties(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "Molecular Weight": round(Descriptors.MolWt(mol), 2),
        "LogP (cLogP)": round(Descriptors.MolLogP(mol), 2),
        "H‑bond Donors": Lipinski.NumHDonors(mol),
        "H‑bond Acceptors": Lipinski.NumHAcceptors(mol),
        "Rotatable Bonds": Lipinski.NumRotatableBonds(mol),
        "Heavy Atoms": Descriptors.HeavyAtomCount(mol),
        "TPSA": round(Descriptors.TPSA(mol), 2),
        "Fraction Csp3": round(Descriptors.FractionCSP3(mol), 2),
        "Aromatic Rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "Saturated Rings": rdMolDescriptors.CalcNumSaturatedRings(mol),
        "Num Rings": rdMolDescriptors.CalcNumRings(mol),
        "Num Atoms": mol.GetNumAtoms(),
        "Num Bonds": mol.GetNumBonds(),
    }

def lipinski_check(props):
    v = []
    if props["Molecular Weight"] > 500: v.append("MW > 500")
    if props["LogP (cLogP)"] > 5: v.append("LogP > 5")
    if props["H‑bond Donors"] > 5: v.append("H-bond donors > 5")
    if props["H‑bond Acceptors"] > 10: v.append("H-bond acceptors > 10")
    return len(v) == 0, v

def drug_likeness_summary(props):
    passed, v = lipinski_check(props)
    return ("✅ Likely good oral bioavailability (Lipinski compliant)."
            if passed else f"⚠️ {len(v)} Lipinski violation(s). May have absorption issues.")

def random_molecule():
    drugs = {
        "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "Paracetamol": "CC(=O)NC1=CC=C(C=C1)O",
        "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "Penicillin G": "CC1(C(=O)N2C(C(=O)NC(CC3=CC=CC=C3)C(=O)O)SC2(C)C)N1C(=O)CC4=CC=CC=C4",
        "Dopamine": "C1=CC(=C(C=C1CCN)O)O",
        "Serotonin": "C1=CC2=C(C=C1O)NC=C2CCN",
        "Glucose": "C(C1C(C(C(C(O1)O)O)O)O)O",
        "Ethanol": "CCO",
        "Cisplatin": "N.N.Cl[Pt]Cl",
        "Morphine": "CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C=C4)O",
        "Nicotine": "CN1CCCC1C2=CN=CC=C2",
    }
    return random.choice(list(drugs.items()))

def get_property_explanation(prop_name):
    explanations = {
        "Molecular Weight": "**Molecular Weight (MW):** Total mass of all atoms. Oral pills usually need MW ≤ 500 Da.",
        "LogP (cLogP)": "**LogP (Fat vs. Water):** Higher = fat-loving. Ideal oral range: 1–3.",
        "H‑bond Donors": "**H-Bond Donors:** `-OH`/`-NH` groups. Limit: ≤ 5.",
        "H‑bond Acceptors": "**H-Bond Acceptors:** O and N atoms. Limit: ≤ 10.",
        "Rotatable Bonds": "**Rotatable Bonds:** Flexible single bonds. Fewer = stiffer molecule.",
        "Heavy Atoms": "**Heavy Atoms:** Count of non-hydrogen atoms.",
        "TPSA": "**TPSA:** Polar surface area. Under 90 Å² can usually enter the brain.",
        "Fraction Csp3": "**Fraction Csp³:** 3D vs. flat (0 = flat, 1 = fully 3D).",
        "Aromatic Rings": "**Aromatic Rings:** Flat rings with alternating double bonds.",
        "Saturated Rings": "**Saturated Rings:** 3D rings with only single bonds.",
        "Num Rings": "**Total Rings:** All closed loops.",
    }
    return explanations.get(prop_name, "Molecular descriptor.")

def display_smiles_help():
    st.sidebar.markdown("""
    ### ✏️ SMILES Writing Guide
    - Atoms: element symbols (`C`, `N`, `O`)
    - Single bonds implicit, double `=`, triple `#`
    - Rings: `C1CC1`; branches: `CC(C)C`
    - Aromatic rings use lowercase (`c1ccccc1`)
    **Examples:** Ethanol `CCO` • Aspirin `CC(=O)OC1=CC=CC=C1C(=O)O`
    """)

# =========================================================
#  PAGE CONFIG + CSS
# =========================================================
st.set_page_config(page_title="🧬 DetectED Bio-Lead R&D Lab", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .main-header {
        font-size: 2.4rem; font-weight: bold;
        background: linear-gradient(45deg, #4facfe, #00f2fe);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        padding: 0.5rem 0;
    }
    .stMarkdown, .stText, .stInfo, .stSuccess, .stWarning, .stError { color: white !important; }

    .stMetric {
        background-color: white !important;
        border-radius: 8px;
        padding: 0.5rem 1rem !important;
        margin: 0.2rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric, .stMetric *, .stMetric p, .stMetric span, .stMetric div, .stMetric label,
    div[data-testid="stMetric"], div[data-testid="stMetric"] *,
    div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] *,
    div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] *,
    div[data-testid="stMetricDelta"], div[data-testid="stMetricDelta"] * {
        color: #000000 !important;
    }
    div[data-testid="stMetricDelta"] svg { color: inherit !important; }

    .stTabs [data-baseweb="tab"] { color: white !important; }
    .stButton button {
        background-color: #4facfe !important; color: white !important;
        border-radius: 8px !important; font-weight: 600;
    }
    .stTextInput input {
        background-color: #1e1e1e !important; color: white !important;
        border: 1px solid #4facfe !important;
    }
    .streamlit-expanderHeader, .streamlit-expanderContent { color: white !important; }
</style>
""", unsafe_allow_html=True)

# =========================================================
#  SESSION STATE
# =========================================================
defaults = {
    "selected_team": None, "level": 1, "current_smiles": "CCO",
    "baseline_props": None, "revealed": False,
    "history": [], "quick_smiles": None, "quick_name": None,
    "structure_revealed": False,
    "pred_pill": "— select —", "pred_bbb": "— select —",
    "diag_correct": False, "diag_prop": "— select —",
    "l3_step": 0, "celebrated": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
#  SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("### 🧬 DetectED R&D Lab")
    st.markdown("*Science Fair Bio-Lead Challenge*")
    st.markdown("---")

    st.markdown("### 1️⃣ Select Your Team")
    team_choice = st.radio(
        "Choose your assigned team:",
        ["Free Explore Mode", "Team A", "Team B", "Team C", "Team D", "Team E"],
        index=0,
    )

    if team_choice != st.session_state.selected_team:
        st.session_state.selected_team = team_choice
        st.session_state.level = 1
        st.session_state.revealed = False
        st.session_state.structure_revealed = False
        st.session_state.pred_pill = "— select —"
        st.session_state.pred_bbb = "— select —"
        st.session_state.diag_correct = False
        st.session_state.diag_prop = "— select —"
        st.session_state.l3_step = 0
        st.session_state.celebrated = False
        if team_choice in TEAM_MISSIONS:
            smi = TEAM_MISSIONS[team_choice]["smiles"]
            st.session_state.current_smiles = smi
            st.session_state.baseline_props = compute_properties(smi)
        else:
            st.session_state.baseline_props = None
        st.rerun()

    if team_choice in TEAM_MISSIONS:
        mission = TEAM_MISSIONS[team_choice]
        st.success(f"{team_choice}: {mission['division']}")
        st.markdown(f"Current Stage: Level {st.session_state.level} of 3")
        st.progress(st.session_state.level / 3)
        st.markdown("---")
        st.markdown("### 🪜 Level Progression")

        if st.session_state.level == 1:
            if not st.session_state.structure_revealed:
                st.info("🔒 Reveal the 2D structure below before unlocking Level 2.")
            else:
                st.info("🔒 Compare your sketch with the revealed structure, then unlock Level 2.")
                if st.button("✅ Unlock Level 2"):
                    st.session_state.level = 2
                    st.rerun()
        elif st.session_state.level == 2:
            preds_done = (
                st.session_state.pred_pill != "— select —"
                and st.session_state.pred_bbb != "— select —"
            )
            if not preds_done:
                st.info("🔒 Lock in your two predictions below before unlocking Level 3.")
            elif not st.session_state.diag_correct:
                st.info("🔒 Diagnose which property fails the BBB rule before unlocking Level 3.")
            else:
                st.success("✅ Prediction + diagnosis complete!")
                if st.button("✅ Unlock Level 3"):
                    st.session_state.level = 3
                    st.rerun()
        elif st.session_state.level == 3:
            if st.session_state.l3_step >= 3:
                st.success("🎯 Engineering target achieved!")
                if not st.session_state.revealed:
                    if st.button("🏆 Finish & Reveal Compound Name"):
                        st.session_state.revealed = True
                        st.rerun()
            else:
                st.warning(f"🎯 Level 3: Step {st.session_state.l3_step + 1} of 3")

        if st.button("🔄 Reset Team Progress"):
            smi = mission["smiles"]
            st.session_state.current_smiles = smi
            st.session_state.baseline_props = compute_properties(smi)
            st.session_state.level = 1
            st.session_state.revealed = False
            st.session_state.structure_revealed = False
            st.session_state.pred_pill = "— select —"
            st.session_state.pred_bbb = "— select —"
            st.session_state.diag_correct = False
            st.session_state.diag_prop = "— select —"
            st.session_state.l3_step = 0
            st.session_state.celebrated = False
            st.rerun()
    else:
        st.markdown("---")
        st.markdown("### 🎯 Quick Actions")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("💊 Aspirin"):
                st.session_state.quick_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
                st.session_state.quick_name = "Aspirin"
        with c2:
            if st.button("☕ Caffeine"):
                st.session_state.quick_smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
                st.session_state.quick_name = "Caffeine"
        c3, c4 = st.columns(2)
        with c3:
            if st.button("🍷 Ethanol"):
                st.session_state.quick_smiles = "CCO"
                st.session_state.quick_name = "Ethanol"
        with c4:
            if st.button("🎲 Random"):
                n, s = random_molecule()
                st.session_state.quick_smiles = s
                st.session_state.quick_name = n

    # ===== DR. MOLECULE (sidebar, always visible) =====
    st.markdown("---")
    mascot_sidebar(
        st.session_state.selected_team if st.session_state.selected_team in TEAM_MISSIONS else "_",
        st.session_state.level,
    )

    st.markdown("---")
    display_smiles_help()
    st.markdown("---")
    st.caption("Built with ❤️ by DetectED")

# =========================================================
#  HEADER
# =========================================================
st.markdown('<div class="main-header">🧬 DetectED Bio-Lead R&D Challenge</div>', unsafe_allow_html=True)
is_team_mode = st.session_state.selected_team in TEAM_MISSIONS
active_mission = TEAM_MISSIONS[st.session_state.selected_team] if is_team_mode else None

# =========================================================
#  LEVEL 1 SMILES SAMPLE GUIDE
# =========================================================
with st.expander("📘 HOW TO DRAW SMILES: Visual Examples & Cheat Sheet",
                 expanded=(is_team_mode and st.session_state.level == 1)):
    st.markdown("""
### How Chemical Drawings Work
1. **Corners & line ends = Carbon atoms.**
2. **Hydrogens on carbon are hidden.**
3. **O, N, and their H's are written out** (-OH, -NH2).
4. **SMILES symbols:** `=` double bond, `#` triple, `( )` branch,
   matching numbers (`1...1`) = ring, lowercase `c` = aromatic.
""")
    st.markdown("#### 🔍 Core Examples")
    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        st.markdown("**Sample 1: Chain**"); st.code("CCO")
        safe_image(mol_to_image("CCO", size=(260, 140)), caption="Ethanol")
    with ex2:
        st.markdown("**Sample 2: Branch + =O**"); st.code("CC(=O)O")
        safe_image(mol_to_image("CC(=O)O", size=(260, 140)), caption="Acetic Acid")
    with ex3:
        st.markdown("**Sample 3: Ring**"); st.code("c1ccccc1O")
        safe_image(mol_to_image("c1ccccc1O", size=(260, 140)), caption="Phenol")

    st.markdown("#### 🧪 Examples Similar to Your Team Molecules")
    more_examples = [
        ("CC(C)C", "Branched chain (isobutane) — ( ) = branch"),
        ("CCN", "Ethylamine — trailing N = amine (like dopamine/serotonin)"),
        ("c1ccccc1CCN", "Phenethylamine — aromatic ring + CH2CH2NH2 chain"),
        ("CC=C", "Propene — chain with a double bond"),
        ("CC(=O)OC", "Methyl acetate — ester (like aspirin's core)"),
        ("c1ccccc1C(=O)O", "Benzoic acid — aromatic ring + carboxylic acid"),
        ("c1ccc2ccccc2c1", "Naphthalene — fused rings (like serotonin's indole core)"),
    ]
    for row_start in range(0, len(more_examples), 3):
        cols = st.columns(3)
        for col, (smi, cap) in zip(cols, more_examples[row_start:row_start + 3]):
            with col:
                st.code(smi)
                safe_image(mol_to_image(smi, size=(260, 140)), caption=cap)

    st.markdown("""
#### 🧭 Cheat Sheet: Reading Your Team's SMILES
- **`C1=CC(...)C=C1...`** → 6-membered aromatic ring with side chain
- **`CCN` at the end** → 2-carbon chain ending in amine (`-CH₂-CH₂-NH₂`)
- **`O` and `N` standing alone** → -OH or -NH₂ groups
- **`C(=O)O`** → carboxylic acid (`-COOH`)
- **`C(=O)O` + another `O`** → ester (`-COO-`)
- **`( )`** → branch off main chain
- **`1...1` or `2...2`** → ring closure
""")

# =========================================================
#  TEAM MISSION BANNERS + DR. MOLECULE INLINE
# =========================================================
if is_team_mode:
    st.markdown("---")
    if st.session_state.level == 1:
        st.info(f"""
### 🚩 LEVEL 1: Decode Your Raw Compound ({st.session_state.selected_team})
**Your Assigned SMILES:** `{active_mission['smiles']}`

**Step 1 — Sketch it.** Use the Sample Guide above to draw this molecule on your worksheet.
**Step 2 — Check it.** Click **🔓 Reveal Verified 2D Structure** below.
**Step 3 — Unlock.** Once compared, click **✅ Unlock Level 2** in the sidebar.
""")
        mascot_inline(
            st.session_state.selected_team,
            "Psst — no peeking at the 2D structure until you've sketched it! Trust me, it's more fun that way. 🎨",
            "thinking",
        )
    elif st.session_state.level == 2:
        st.info(f"""
### 🚩 LEVEL 2: Clinical Viability ({st.session_state.selected_team})
**Step 1 — Predict.** Can it be swallowed? Can it reach the brain?
**Step 2 — Diagnose.** After seeing the numbers, identify which property fails.
**Step 3 — Unlock.** Only then can you proceed to Level 3.
""")
        mascot_inline(
            st.session_state.selected_team,
            "Look at the structure. Does it *look* like it can cross the brain's fatty barrier? Make your call before I show you the numbers! 🔮",
            "thinking",
        )
    elif st.session_state.level == 3:
        st.warning(f"""
### 🚩 LEVEL 3: Lead Optimization ({st_session_state.selected_team if 'session_state' in dir() else st.session_state.selected_team})
⚠️ **Flaw:** {active_mission['flaw']}

🎯 **Target:** {active_mission['goal_text']}
""")
        with st.expander("💡 Need a hint? Open the structural recipe", expanded=False):
            st.markdown(active_mission["hint"])
            st.markdown("""
---
**How to use the editor below:**
1. Click the **✏️ Draw Structure** tab.
2. Use the toolbar to **add atoms** (click a bond, pick O or N) or **delete** (select and press Delete).
3. Click **Apply** inside the drawing box when done.
4. Watch the **Δ metrics** update below — green means moving toward the target.
""")
        with st.expander("📐 Structure → Property cheat sheet"):
            st.markdown("""
| If you want to… | Do this structurally | Affects |
|---|---|---|
| **Raise LogP** (more greasy) | Remove -OH / -NH₂, or add -CH₃ / benzene | LogP ↑, TPSA ↓ |
| **Lower LogP** (less greasy) | Add -OH / -NH₂ / =O | LogP ↓, TPSA ↑ |
| **Lower TPSA** | Remove N or O atoms, or cap -OH as -OCH₃ | TPSA ↓ |
| **Raise Fraction Csp³** | Add saturated rings or chains | Csp³ ↑ |
| **Add H-bond donors** | Add -OH or -NH₂ | donors ↑, TPSA ↑ |
| **Add rotatable bonds** | Add -CH₂- chains | rot. bonds ↑, MW ↑ |
| **Add molecular weight** | Add -CH₂- (~14 Da) or -CH₃ (~15 Da) | MW ↑ |
""")
        mascot_inline(
            st.session_state.selected_team,
            "Time to engineer! Open the hint if you're stuck. I'm rooting for you. 🛠️",
            "excited",
        )

    if st.session_state.revealed:
        st.success(f"""
### 🏆 R&D COMPLETE — {st.session_state.selected_team}
* **Compound:** {active_mission['real_name']}
* **Role:** {active_mission['role']}
* Prepare your 60-second pitch!
""")
        mascot_inline(
            st.session_state.selected_team,
            DR_SUCCESS.get(st.session_state.selected_team, DR_SUCCESS["_"]),
            "happy",
        )

# =========================================================
#  QUICK ACTION / INPUT
# =========================================================
if st.session_state.quick_smiles:
    st.session_state.current_smiles = st.session_state.quick_smiles
    st.session_state.quick_smiles = None
smiles = st.session_state.current_smiles

# =========================================================
#  INPUT TABS
# =========================================================
st.markdown("### ✏️ Draw or Input Your Molecule")
tab1, tab2, tab3 = st.tabs(["✏️ Draw Structure", "⌨️ Type SMILES", "📚 Examples"])

if not is_team_mode:
    with tab1:
        try:
            drawn = st_ketcher(smiles)
            if drawn and drawn != smiles and Chem.MolFromSmiles(drawn):
                st.session_state.current_smiles = drawn
                st.rerun()
        except Exception as e:
            st.error(f"Editor error: {e}")
    with tab2:
        manual = st.text_input("SMILES:", value=smiles)
        if st.button("🔍 Analyze SMILES") and Chem.MolFromSmiles(manual):
            st.session_state.current_smiles = manual
            st.rerun()
    with tab3:
        examples = {
            "💊 Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
            "💊 Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
            "💊 Paracetamol": "CC(=O)NC1=CC=C(C=C1)O",
            "☕ Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "🧬 Dopamine": "C1=CC(=C(C=C1CCN)O)O",
            "🧬 Serotonin": "C1=CC2=C(C=C1O)NC=C2CCN",
        }
        cols = st.columns(3)
        for i, (n, s) in enumerate(examples.items()):
            with cols[i % 3]:
                if st.button(n, key=f"ex_{i}"):
                    st.session_state.current_smiles = s
                    st.rerun()
else:
    if st.session_state.level == 3:
        st.markdown("### ✏️ Molecular Engineering Editor")
        drawn = st_ketcher(smiles)
        if drawn and drawn != smiles:
            if Chem.MolFromSmiles(drawn):
                st.session_state.current_smiles = drawn
                st.rerun()
            else:
                st.error("⚠️ Invalid structure. Check atom connections.")
    else:
        st.info("🔒 Structure editor unlocks at Level 3.")

# =========================================================
#  ANALYSIS
# =========================================================
mol = Chem.MolFromSmiles(st.session_state.current_smiles)
if mol:
    props = compute_properties(st.session_state.current_smiles)
    passed_lip, violations = lipinski_check(props)
    pubchem_info = get_molecule_info(st.session_state.current_smiles)

    if is_team_mode and not st.session_state.revealed:
        st.markdown(f"## 🧪 {st.session_state.selected_team} Candidate: [IDENTITY LOCKED]")
    else:
        name = get_molecule_name(st.session_state.current_smiles)
        st.markdown(f"## 🧪 {name if name else 'Unknown compound'}")

    if not st.session_state.history or st.session_state.history[-1][0] != st.session_state.current_smiles:
        st.session_state.history.append(
            (st.session_state.current_smiles, get_molecule_name(st.session_state.current_smiles))
        )

    # ===== LEVEL 3 TRACKER WITH DR. MOLECULE REACTIONS =====
    if is_team_mode and st.session_state.level == 3 and st.session_state.baseline_props:
        base = st.session_state.baseline_props
        goal_met = active_mission["check_func"](base, props, passed_lip)

        if goal_met and st.session_state.l3_step < 3:
            st.session_state.l3_step = 3

        # Celebration on first success
        if goal_met and not st.session_state.celebrated:
            st.session_state.celebrated = True
            st.balloons()
            st.snow()

        step_cols = st.columns(3)
        step_cols[0].metric("Step 1: Diagnose", "✅" if st.session_state.l3_step >= 1 else "⏳")
        step_cols[1].metric("Step 2: Engineer", "✅" if st.session_state.l3_step >= 2 else "⏳")
        step_cols[2].metric("Step 3: Verify", "✅" if st.session_state.l3_step >= 3 else "⏳")

        if goal_met:
            st.success("🎉 ENGINEERING TARGET ACHIEVED!")
            mascot_inline(
                st.session_state.selected_team,
                DR_SUCCESS.get(st.session_state.selected_team, DR_SUCCESS["_"]),
                "happy",
            )
        else:
            st.info(f"⏳ Target not met: {active_mission['goal_text']}")
            st.caption(f"🎯 {active_mission['goal_short']}")
            mascot_inline(
                st.session_state.selected_team,
                DR_FAIL.get(st.session_state.selected_team, DR_FAIL["_"]),
                "sad",
            )

        d = st.columns(5)
        d[0].metric("MW", f"{props['Molecular Weight']} Da",
                    delta=round(props['Molecular Weight'] - base['Molecular Weight'], 2))
        d[1].metric("LogP", props['LogP (cLogP)'],
                    delta=round(props['LogP (cLogP)'] - base['LogP (cLogP)'], 2))
        d[2].metric("TPSA", f"{props['TPSA']} Å²",
                    delta=round(props['TPSA'] - base['TPSA'], 2), delta_color="inverse")
        d[3].metric("H-Bond Donors", props['H‑bond Donors'],
                    delta=props['H‑bond Donors'] - base['H‑bond Donors'])
        d[4].metric("Fraction Csp³", f"{props['Fraction Csp3']:.2f}",
                    delta=round(props['Fraction Csp3'] - base['Fraction Csp3'], 2))

    # 2D + properties
    col_img, col_props = st.columns([1, 1])
    with col_img:
        gate_structure = (
            is_team_mode
            and st.session_state.level == 1
            and not st.session_state.structure_revealed
        )
        if gate_structure:
            st.markdown("### 📝 Sketch First!")
            st.info("Use the **Sample Guide** at the top to draw your molecule. Then click below to check.")
            if st.button("🔓 Reveal Verified 2D Structure", key="reveal_2d"):
                st.session_state.structure_revealed = True
                st.rerun()
            st.caption("🔒 2D structure, SMILES, and PubChem info are hidden until you reveal them.")
        else:
            img = mol_to_image(st.session_state.current_smiles)
            if img:
                safe_image(img, caption="Verified 2D Skeletal Structure")
                buffered = BytesIO(); img.save(buffered, format="PNG")
                b64 = base64.b64encode(buffered.getvalue()).decode()
                st.markdown(
                    f'<a href="data:image/png;base64,{b64}" download="molecule.png" '
                    f'style="color:#4facfe;">⬇️ Download 2D PNG</a>',
                    unsafe_allow_html=True,
                )
            st.code(f"SMILES: {st.session_state.current_smiles}", language="text")
            if pubchem_info:
                with st.expander("📋 PubChem Information"):
                    st.write(f"**Formula:** {pubchem_info['formula']}")
                    st.write(f"**MW:** {pubchem_info['weight']} Da")
                    st.write(f"**IUPAC:** {pubchem_info['iupac']}")
                    st.write(f"**InChIKey:** `{pubchem_info['inchikey']}`")

    with col_props:
        if is_team_mode and st.session_state.level == 1:
            st.warning("🔒 Properties locked — click Unlock Level 2 in the sidebar.")
        else:
            st.markdown("### 📊 Molecular Properties")
            c1, c2 = st.columns(2)
            with c1:
                st.metric("MW", f"{props['Molecular Weight']} Da", help=get_property_explanation("Molecular Weight"))
                st.metric("LogP", props["LogP (cLogP)"], help=get_property_explanation("LogP (cLogP)"))
                st.metric("H‑bond Donors", props["H‑bond Donors"], help=get_property_explanation("H‑bond Donors"))
                st.metric("TPSA", f"{props['TPSA']} Å²", help=get_property_explanation("TPSA"))
            with c2:
                st.metric("H‑bond Acceptors", props["H‑bond Acceptors"], help=get_property_explanation("H‑bond Acceptors"))
                st.metric("Rotatable Bonds", props["Rotatable Bonds"], help=get_property_explanation("Rotatable Bonds"))
                st.metric("Fraction Csp³", f"{props['Fraction Csp3']:.2f}", help=get_property_explanation("Fraction Csp3"))
                st.metric("Total Rings", props['Num Rings'], help=get_property_explanation("Num Rings"))

    # LEVEL 2 PREDICT + DIAGNOSE
    if is_team_mode and st.session_state.level == 2:
        st.markdown("---")
        st.markdown("### 🔮 Step 1: Make Your Prediction")
        st.caption("Before looking at the numbers, guess based on the structure.")
        p1, p2 = st.columns(2)
        with p1:
            pred_pill = st.radio(
                "Can a patient swallow this as an oral pill?",
                ["— select —", "Yes", "No"],
                key="pred_pill_radio",
                index=["— select —", "Yes", "No"].index(st.session_state.pred_pill),
            )
            if pred_pill != st.session_state.pred_pill:
                st.session_state.pred_pill = pred_pill
                st.rerun()
        with p2:
            pred_bbb = st.radio(
                "Can it cross the Blood-Brain Barrier?",
                ["— select —", "Yes", "No"],
                key="pred_bbb_radio",
                index=["— select —", "Yes", "No"].index(st.session_state.pred_bbb),
            )
            if pred_bbb != st.session_state.pred_bbb:
                st.session_state.pred_bbb = pred_bbb
                st.rerun()

        preds_done = (
            st.session_state.pred_pill != "— select —"
            and st.session_state.pred_bbb != "— select —"
        )
        if not preds_done:
            st.info("👆 Lock in both predictions above to unlock the property panel.")
        else:
            st.success("✅ Predictions locked! Now scroll down to see the numbers and diagnose.")

    # Clinical panels
    if not is_team_mode or st.session_state.level >= 2:
        st.markdown("---")
        st.markdown("### 💊 Drug-likeness Assessment")
        with st.expander("📚 What is Lipinski's Rule of 5?"):
            st.markdown("MW ≤ 500 · LogP ≤ 5 · H-bond donors ≤ 5 · H-bond acceptors ≤ 10")
        if passed_lip:
            st.success("✅ Passes Lipinski Rule of 5.")
        else:
            st.warning(f"⚠️ Fails Lipinski: {', '.join(violations)}")
        st.info(drug_likeness_summary(props))

        bbb_ok = (props["TPSA"] <= 90) and (1.0 <= props["LogP (cLogP)"] <= 4.0) and (props["Molecular Weight"] <= 450)
        if bbb_ok:
            st.success("🧠 Enters brain: high BBB permeability.")
        else:
            st.warning("🚧 Blocked from brain: low BBB permeability.")

        if is_team_mode and st.session_state.level == 2:
            preds_done = (
                st.session_state.pred_pill != "— select —"
                and st.session_state.pred_bbb != "— select —"
            )
            if preds_done:
                st.markdown("### 🩺 Step 2: Diagnose the Result")
                bbb_rule = {
                    "TPSA": ("≤ 90", props["TPSA"] <= 90),
                    "LogP (cLogP)": ("1.0–4.0", 1.0 <= props["LogP (cLogP)"] <= 4.0),
                    "Molecular Weight": ("≤ 450", props["Molecular Weight"] <= 450),
                }
                if bbb_ok:
                    st.success("✅ All three BBB properties pass — no failing property to diagnose.")
                    st.session_state.diag_correct = True
                else:
                    culprits = [k for k, (_, ok) in bbb_rule.items() if not ok]
                    options = ["— select —"] + list(bbb_rule.keys())
                    current = st.session_state.diag_prop if st.session_state.diag_prop in options else "— select —"
                    diagnosis = st.radio(
                        "The molecule fails the BBB rule. Which property is out of range? "
                        "(Rule: TPSA ≤ 90, LogP 1.0–4.0, MW ≤ 450)",
                        options,
                        key="diag_radio",
                        index=options.index(current),
                    )
                    if diagnosis != st.session_state.diag_prop:
                        st.session_state.diag_prop = diagnosis
                        st.session_state.diag_correct = diagnosis in culprits
                        st.rerun()

                    if diagnosis == "— select —":
                        st.info("👆 Pick the property you think is failing.")
                    elif diagnosis in culprits:
                        val = props[diagnosis]
                        rule = bbb_rule[diagnosis][0]
                        st.success(f"✅ Correct — **{diagnosis}** = {val}. Rule requires {rule}.")
                    else:
                        st.warning(f"❌ Not quite. **{diagnosis}** is within range. Compare each number to the BBB rule.")

        with st.expander("🔍 Find Similar Molecules"):
            refs = {
                "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
                "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
                "Paracetamol": "CC(=O)NC1=CC=C(C=C1)O",
                "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
                "Morphine": "CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C=C4)O",
            }
            fp = Chem.RDKFingerprint(mol)
            sims = []
            for n, s in refs.items():
                m = Chem.MolFromSmiles(s)
                if m:
                    sims.append((n, Chem.DataStructs.TanimotoSimilarity(fp, Chem.RDKFingerprint(m))))
            sims.sort(key=lambda x: x[1], reverse=True)
            for n, s in sims[:3]:
                st.progress(min(max(s, 0.0), 1.0), text=f"{n}: {s:.1%} similarity")

    # 3D viewer
    with st.expander("🧬 3D Structure Viewer (Interactive)"):
        try:
            mh = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mh, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mh)
            pdb = Chem.MolToPDBBlock(mh)
            viewer = py3Dmol.view(width=400, height=400)
            viewer.addModel(pdb, "pdb")
            viewer.setStyle({"stick": {}, "sphere": {"scale": 0.2}})
            viewer.zoomTo()
            components.html(viewer._make_html(), height=450, width=450)
        except Exception as e:
            st.error(f"3D viewer error: {e}")

    # Did you know?
    with st.expander("📖 Did you know?"):
        facts = {
            "Aspirin": "First synthesized in 1897; one of the most widely used medications.",
            "Ibuprofen": "Discovered in the 1960s during rheumatoid arthritis research.",
            "Caffeine": "World's most widely consumed psychoactive substance.",
            "Dopamine": "A neurotransmitter involved in reward and motor control.",
            "Serotonin": "Contributes to well-being and happiness.",
            "Ethanol": "Produced by fermentation for thousands of years.",
            "Morphine": "One of the oldest painkillers, isolated from opium in 1804.",
            "Nicotine": "Named after Jean Nicot, who introduced tobacco to France.",
        }
        n = get_molecule_name(st.session_state.current_smiles)
        if n in facts:
            st.write(f"🧪 **{n}:** {facts[n]}")
        else:
            st.write("🧪 Explore its properties!")

    # Export
    with st.expander("💾 Export Data"):
        c1, c2, c3 = st.columns(3)
        n = get_molecule_name(st.session_state.current_smiles) or "molecule"
        with c1:
            st.download_button("📋 Download SMILES", data=st.session_state.current_smiles,
                               file_name=f"{n}.smi", mime="text/plain")
        with c2:
            df = pd.DataFrame([props])
            st.download_button("📊 Properties (CSV)", data=df.to_csv(index=False),
                               file_name=f"{n}_properties.csv", mime="text/csv")
        with c3:
            st.download_button("🧪 Download SDF", data=Chem.MolToMolBlock(mol),
                               file_name=f"{n}.sdf", mime="chemical/x-mdl-sdfile")

    # Quiz
    with st.expander("🧠 Interactive Quiz"):
        q = st.selectbox("Question:", ["What does LogP measure?",
                                       "Lipinski limit for H-bond donors?",
                                       "What does TPSA stand for?"])
        if st.button("Show Answer"):
            answers = {
                "What does LogP measure?": "Lipophilicity (fat-liking ability)",
                "Lipinski limit for H-bond donors?": "≤ 5 donors",
                "What does TPSA stand for?": "Topological Polar Surface Area",
            }
            st.info(f"**Answer:** {answers[q]}")

# =========================================================
#  HISTORY
# =========================================================
st.markdown("---")
st.markdown("### 📜 Recent Molecules")
if st.session_state.history:
    cols = st.columns(min(len(st.session_state.history), 5))
    for i, (s, n) in enumerate(st.session_state.history[-5:]):
        with cols[i % len(cols)]:
            if st.button(n or f"Mol {i+1}", key=f"h_{i}"):
                st.session_state.current_smiles = s
                st.rerun()
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()
else:
    st.write("No molecules viewed yet.")

# =========================================================
#  FOOTER
# =========================================================
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; padding:1rem;">
    <p>🧬 DetectED Molecule Explorer v3.3 | Team R&D + Dr. Molecule</p>
</div>
""", unsafe_allow_html=True)
