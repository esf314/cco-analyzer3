import streamlit as st
import math
from typing import List, Dict, Tuple
import numpy as np

st.set_page_config(page_title="CCO Analyzer — V2.3 (fix)", page_icon="🧭", layout="centered")

# -------------------------------
# DEFAULT PERMUTATION (safe remapped circle)
DEFAULT_PERM = [0, 13, 32, 5, 24, 17, 2, 29, 8, 21, 34, 3, 26, 11, 20, 7, 30, 15,
                4, 33, 10, 27, 12, 25, 6, 31, 16, 9, 28, 19, 14, 1, 18, 35, 22, 23, 36]

# -------------------------------
# CLUSTERS (organic sizes, neutral groups)
CLUSTERS = {
    "C1": [0, 1, 2, 3, 4],
    "C2": [5, 6, 7, 8, 9],
    "C3": [10, 11, 12, 13, 14],
    "C4": [15, 16, 17, 18, 19],
    "C5": [20, 21, 22, 23, 24],
    "C6": [25, 26, 27, 28],
    "C7": [29, 30, 31, 32],
    "C8": [33, 34, 35, 36],
}
CLUSTER_RING = ["C1","C2","C3","C4","C5","C6","C7","C8"]

def cluster_neighbors(cid: str) -> Tuple[str,str]:
    idx = CLUSTER_RING.index(cid)
    left = CLUSTER_RING[(idx-1) % len(CLUSTER_RING)]
    right = CLUSTER_RING[(idx+1) % len(CLUSTER_RING)]
    return left, right

def element_cluster(x: int) -> str:
    for cid, members in CLUSTERS.items():
        if x in members:
            return cid
    return "?"

def guide_of(cid: str) -> int:
    m = CLUSTERS[cid]
    return m[len(m)//2]

# -------------------------------
# ORBIT MODES
# -------------------------------
def make_circular_order(mode: str, custom_perm: list) -> list:
    if mode == "Sequencial":
        return list(range(37))
    # Remapeado
    if custom_perm and len(custom_perm) == 37 and sorted(custom_perm) == list(range(37)):
        return custom_perm
    return DEFAULT_PERM

def idx_in_circle(circle: list, x: int) -> int:
    return circle.index(x)

def orbitals(circle: list, center: int, k_each_side: int = 4) -> list:
    n = len(circle)
    ci = idx_in_circle(circle, center)
    res_left = [(ci - i) % n for i in range(1, k_each_side+1)]
    res_right = [(ci + i) % n for i in range(1, k_each_side+1)]
    left_vals = [circle[i] for i in reversed(res_left)]
    right_vals = [circle[i] for i in res_right]
    return left_vals + [center] + right_vals

# -------------------------------
# STATS
# -------------------------------
def recency_weights(n: int, half_life: int = 10) -> np.ndarray:
    if n <= 0:
        return np.array([])
    decay = math.log(2) / max(half_life,1)
    raw = np.array([math.exp(-decay*(n-1-i)) for i in range(n)])
    raw /= raw.sum() if raw.sum() > 0 else 1.0
    return raw

def z_score(actual: float, expected: float, std: float) -> float:
    if std <= 1e-9:
        return 0.0
    return (actual - expected) / std

def cluster_counts(seq: list) -> Dict[str,int]:
    d = {cid: 0 for cid in CLUSTERS}
    for x in seq:
        cid = element_cluster(x)
        if cid in d:
            d[cid] += 1
    return d

def neighbor_coherence(active_counts: Dict[str,int]) -> float:
    tot = 0.0
    pairs = 0
    for cid in CLUSTERS.keys():
        left,right = cluster_neighbors(cid)
        base = active_counts[cid]
        tot += 0.5*((active_counts[left]+active_counts[right])/2.0) + 0.5*base
        pairs += 1
    if pairs == 0:
        return 0.0
    maxc = max(active_counts.values()) if active_counts else 1
    denom = pairs * max(1,maxc)
    return min(1.0, tot/denom) if denom>0 else 0.0

def alt_pressure(seq: list) -> float:
    if len(seq) < 2:
        return 0.0
    changes = 0; total = 0
    prev = element_cluster(seq[0])
    for x in seq[1:]:
        cur = element_cluster(x)
        if cur != "?" and prev != "?":
            if cur != prev: changes += 1
            total += 1; prev = cur
    return changes/total if total>0 else 0.0

def sequence_pressure(seq: list) -> float:
    if len(seq) < 2:
        return 0.0
    stays = 0; total = 0
    prev = element_cluster(seq[0])
    for x in seq[1:]:
        cur = element_cluster(x)
        if cur != "?" and prev != "?":
            if cur == prev: stays += 1
            total += 1; prev = cur
    return stays/total if total>0 else 0.0

def expected_counts(n: int) -> Dict[str, float]:
    total = sum(len(v) for v in CLUSTERS.values())
    return {cid: n*(len(CLUSTERS[cid])/total) for cid in CLUSTERS}

def std_counts(n: int) -> Dict[str, float]:
    total = sum(len(v) for v in CLUSTERS.values())
    res = {}
    for cid in CLUSTERS:
        p = len(CLUSTERS[cid])/total
        var = n*p*(1-p)
        res[cid] = math.sqrt(max(var, 1e-9))
    return res

def pick_focal_cluster(seq: list, weights: np.ndarray) -> str:
    n = len(seq)
    if n == 0:
        return "C1"
    wcounts = {cid: 0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid = element_cluster(x)
        if cid in wcounts:
            wcounts[cid] += weights[i]
    scale = n
    wcounts_scaled = {cid: wcounts[cid]*scale for cid in wcounts}
    exp = expected_counts(n)
    std = std_counts(n)
    best_cid = "C1"; best_z = 1e9
    for cid in CLUSTERS:
        z = z_score(wcounts_scaled[cid], exp[cid], std[cid])
        if z < best_z:
            best_z = z; best_cid = cid
    return best_cid

def sector_convergence(seq: list) -> float:
    K = min(12, len(seq))
    if K < 3: return 0.0
    sub = seq[-K:]
    cnt = cluster_counts(sub)
    score = 0.0; pairs = 0
    for cid in CLUSTERS:
        left,right = cluster_neighbors(cid)
        local = cnt[cid] + 0.6*(cnt[left]+cnt[right])/2.0
        score += local; pairs += 1
    score /= max(1.0, K); score /= len(CLUSTERS)
    return max(0.0, min(1.0, score))

def proximity_component(seq: list, circle: list, focal_center: int, k_each_side: int = 4) -> float:
    if not seq:
        return 0.0
    window = set(orbitals(circle, focal_center, k_each_side))
    weights = recency_weights(len(seq), half_life=8)
    score = 0.0
    for i,x in enumerate(seq):
        if x in window:
            di = abs(idx_in_circle(circle, x) - idx_in_circle(circle, focal_center))
            di = min(di, len(circle)-di)
            closeness = max(0.0, 1.0 - (di/5.0))
            score += weights[i]*closeness
    return min(1.0, score*3.0)

def forecast_confirmation(circle: list, focal_center: int, seq: list) -> float:
    if len(seq) == 0:
        return 0.0
    prox = proximity_component(seq, circle, focal_center, 4)
    conv = sector_convergence(seq)
    base = 0.6*prox + 0.4*conv
    return max(0.0, min(1.0, base))

# -------------------------------
# ANTI-IMPULSO (sempre ativo)
# -------------------------------
def anti_impulso_factor(seq: list) -> float:
    """
    Penaliza momentos caóticos: alternância muito alta e coerência muito baixa
    nos últimos K itens. Retorna fator multiplicativo (0..1).
    """
    K = min(16, len(seq))
    if K < 6:
        return 1.0
    sub = seq[-K:]

    # alternância local
    changes = 0; total = 0
    def cl(x): 
        for cid, mem in CLUSTERS.items():
            if x in mem: return cid
        return "?"
    prev = cl(sub[0])
    for x in sub[1:]:
        cur = cl(x)
        if prev != "?" and cur != "?":
            if cur != prev: changes += 1
            total += 1
            prev = cur
    alt_local = changes/total if total>0 else 0.0

    # coerência local
    cnt = {cid: 0 for cid in CLUSTERS}
    for x in sub:
        cid = cl(x)
        if cid in cnt: cnt[cid] += 1
    coh = neighbor_coherence(cnt)

    if alt_local > 0.7 and coh < 0.25:
        return 0.6
    if alt_local > 0.6 and coh < 0.2:
        return 0.7
    if alt_local > 0.5 and coh < 0.15:
        return 0.8
    return 1.0

# -------------------------------
# COLOR SCHEME (foco)
# -------------------------------
def color_for_focus(num: int) -> str:
    if num == 0:
        return "#D4AF37"  # gold
    if num % 2 == 1:
        return "#E74C3C"  # vermelho premium
    return "#FFFFFF"      # branco (fundo dark)

# -------------------------------
# STATE
# -------------------------------
if "sequence" not in st.session_state:
    st.session_state.sequence = []
if "last_mode" not in st.session_state:
    st.session_state.last_mode = "Remapeado (setorizado)"
if "custom_perm" not in st.session_state:
    st.session_state.custom_perm = None

# -------------------------------
# UI
# -------------------------------

st.title("🧭 CCO Analyzer — V2.3 (fix)")
st.caption("Indicador único reforçado (conservador) com Anti-Impulso sempre ativo. Modo setorizado por padrão.")

with st.expander("🔧 Configurações", expanded=False):
    mode = st.selectbox("Modo de Órbita", ["Remapeado (setorizado)", "Sequencial"], index=0 if st.session_state.last_mode.startswith("Remapeado") else 1)
    perm_txt = st.text_area("Permutação personalizada (37 números 0–36, separados por espaço). Opcional.", height=80, placeholder="ex.: 0 13 32 5 ... 36")
    def parse_perm(s: str):
        s = s.strip()
        if not s: return None
        out = []
        for tok in s.replace(",", " ").split():
            try:
                v = int(tok)
                out.append(v)
            except:
                pass
        if len(out)==37 and sorted(out)==list(range(37)):
            return out
        return None
    custom_perm = parse_perm(perm_txt)
    st.session_state.custom_perm = custom_perm
    st.session_state.last_mode = mode

    half_life = st.slider("Half-life (recência)", 4, 20, 10, 1)
    w_z = st.slider("Peso: Sub/over (z)", 0.0, 1.0, 0.35, 0.05)
    w_coh = st.slider("Peso: Coerência vizinhos", 0.0, 1.0, 0.30, 0.05)
    w_alt = st.slider("Peso: Alternância", 0.0, 1.0, 0.20, 0.05)
    w_seq = st.slider("Peso: Sequência", 0.0, 1.0, 0.15, 0.05)
    ssum = max(1e-9, w_z+w_coh+w_alt+w_seq)
    w_z, w_coh, w_alt, w_seq = w_z/ssum, w_coh/ssum, w_alt/ssum, w_seq/ssum

st.markdown("### 1) Carregar base inicial")
bulk = st.text_area("Cole de 20 a 50 valores (0–36), do mais antigo → mais recente:", height=120, placeholder="ex.: 9 15 4 2 4 34 21 ...")
c1, c2 = st.columns(2)
with c1:
    if st.button("Carregar base"):
        vals = []
        for tok in bulk.replace(",", " ").split():
            try:
                v = int(tok)
                if 0 <= v <= 36:
                    vals.append(v)
            except:
                pass
        if len(vals) < 20:
            st.error("Insira pelo menos 20 valores válidos (0–36).")
        else:
            st.session_state.sequence = vals[-max(40,20):]
            st.success(f"Base carregada com {len(st.session_state.sequence)} valores.")
with c2:
    if st.button("Limpar tudo"):
        st.session_state.sequence = []
        st.warning("Sequência limpa.")

st.markdown("---")
st.markdown("### 2) Inserir novo valor (rápido)")
new_val = st.text_input("Novo valor (0–36)", value="", max_chars=2)
if st.button("Adicionar valor"):
    try:
        v = int(new_val.strip())
        if 0 <= v <= 36:
            st.session_state.sequence.append(v)
            st.success(f"Adicionado: {v}")
            st.experimental_rerun()
        else:
            st.error("Valor fora do intervalo 0–36.")
    except:
        st.error("Digite um inteiro entre 0 e 36.")

# Sequência (mais recente primeiro)
if st.session_state.sequence:
    st.markdown("**Sequência (mais recente primeiro):**")
    st.code(" ".join(str(x) for x in reversed(st.session_state.sequence)), language="text")

st.markdown("---")
st.markdown("### 3) Painel — Indicador Único Reforçado")

seq = st.session_state.sequence
if len(seq) < 5:
    st.info("Carregue a base (≥20) e/ou insira novos valores para ver a análise.")
else:
    circle = make_circular_order(st.session_state.last_mode, st.session_state.custom_perm)

    # Foco
    wtmp = recency_weights(len(seq), half_life=10)
    focal_cluster = pick_focal_cluster(seq, wtmp)
    focal_center = guide_of(focal_cluster)

    # Componentes (conservadores)
    def level1_confidence(seq: list, half_life: int, w_z: float, w_coh: float, w_alt: float, w_seq: float):
        n = len(seq)
        if n == 0: return 0.0, "SEM DADOS", {}, {}
        w = recency_weights(n, half_life=half_life)
        counts = cluster_counts(seq)
        altp = alt_pressure(seq)
        seqp = sequence_pressure(seq)
        coherence = neighbor_coherence(counts)
        scale = n
        wcounts = {cid: 0.0 for cid in CLUSTERS}
        for i,x in enumerate(seq):
            cid = element_cluster(x)
            if cid in wcounts:
                wcounts[cid] += w[i]
        wcounts_scaled = {cid: wcounts[cid]*scale for cid in wcounts}
        exp = expected_counts(n)
        std = std_counts(n)
        z_vals = {cid: z_score(wcounts_scaled[cid], exp[cid], std[cid]) for cid in CLUSTERS}
        min_z = min(z_vals.values()) if z_vals else 0.0
        z_component = 1.0/(1.0 + math.exp( min_z + 0.5 ))
        coh_component = coherence
        alt_score = math.exp(-((altp-0.5)**2)/0.08)
        seq_score = math.exp(-((seqp-0.3)**2)/0.08)
        raw = w_z*z_component + w_coh*coh_component + w_alt*alt_score + w_seq*seq_score
        raw = max(0.0, min(1.0, raw))
        pct = round(100.0*raw, 1)
        status = "FRACO"
        if pct >= 80: status = "FORTE"
        elif pct >= 60: status = "BOM"
        elif pct >= 45: status = "REGULAR"
        debug = {"z_component": z_component, "coherence": coherence, "altp": altp, "seqp": seqp}
        z_debug = z_vals
        return pct, status, debug, z_debug

    pct1, status1, debug, z_debug = level1_confidence(seq, 10, 0.35, 0.30, 0.20, 0.15)
    prox = proximity_component(seq, circle, focal_center, 4)
    conv = sector_convergence(seq)
    conf_pred = 0.6*prox + 0.4*conv

    # Anti-Impulso sempre ativo
    anti_factor = anti_impulso_factor(seq)

    # Fusão conservadora (único indicador)
    fused = 0.55*(pct1/100.0) + 0.30*conf_pred + 0.15*conv
    fused *= anti_factor
    fused = max(0.0, min(1.0, fused))
    fused_pct = round(100.0*fused, 1)

    def label_from_pct(p):
        if p >= 82: return "FORTE"
        if p >= 62: return "BOM"
        if p >= 48: return "REGULAR"
        return "FRACO"

    # Exibição — Foco e indicador único
    def colored_focus_html(num: int) -> str:
        color = color_for_focus(num)
        return f'<span style="color:{color}; font-weight:700;">{num}</span>'

    st.markdown(f'🎯 Foco: {colored_focus_html(focal_center)}', unsafe_allow_html=True)
    st.markdown(f'🔥 Confiança Reforçada: {fused_pct}% — {label_from_pct(fused_pct)}')

    with st.expander("Motivos (opcional)", expanded=False):
        st.write(f"Anti-Impulso: fator {round(anti_factor,2)} (1.0 = sem penalidade)")
        st.write("Componentes internos (resumo):")
        st.write(f"- Prontidão base (conservadora): {pct1}%")
        st.write(f"- Proximidade recente ao foco (±4): {round(prox,3)}")
        st.write(f"- Convergência setorial: {round(conv,3)}")
        st.write(f"- Previsão interna: {round(conf_pred,3)}")

st.markdown("---")
st.caption("V2.3 (fix). Indicador único reforçado com Anti-Impulso sempre ativo. Remapeado por padrão.")
