# -*- coding: utf-8 -*-
"""
Kelompok 10 - S-box baru (KNN + Genetic Algorithm) & Enkripsi/Dekripsi Gambar AES-128
Aplikasi Streamlit. Jalankan dengan:  python -m streamlit run app.py
"""
import time
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="S-box KNN-GA & AES Gambar", layout="wide")

# =====================================================================
# A. DASAR GF(2^8), S-BOX AES, DAN 6 KRITERIA UJI
# =====================================================================
def gf_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11B
        b >>= 1
    return r


def gf_inv(a):
    if a == 0:
        return 0
    for b in range(1, 256):
        if gf_mul(a, b) == 1:
            return b


@st.cache_resource
def build_inv():
    return np.array([gf_inv(i) for i in range(256)], dtype=np.uint8)


@st.cache_resource
def build_mul():
    return {k: np.array([gf_mul(i, k) for i in range(256)], dtype=np.uint8)
            for k in (2, 3, 9, 11, 13, 14)}


INV = build_inv()
MUL = build_mul()
BITS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.uint8)
POW2 = (1 << np.arange(8))
PAR = BITS.sum(1) % 2
X = np.arange(256)


def rows_to_K(rows):
    return np.array([[int(c) for c in r] for r in rows], dtype=np.uint8)


def make_sbox(K, c=0x63):
    out = (BITS[INV].astype(np.int64) @ K.T.astype(np.int64)) % 2
    out ^= ((c >> np.arange(8)) & 1)
    return (out * POW2).sum(1).astype(np.uint8)


K_AES = rows_to_K(["10001111", "11000111", "11100011", "11110001",
                   "11111000", "01111100", "00111110", "00011111"])
K44 = rows_to_K(["01010111", "10101011", "11010101", "11101010",
                 "01110101", "10111010", "01011101", "10101110"])
SBOX_AES = make_sbox(K_AES)
SBOX44_PAPER = make_sbox(K44)


def is_bijective(S):
    return len(set(np.asarray(S).tolist())) == 256


def is_balanced(S):
    return all(int(BITS[S][:, j].sum()) == 128 for j in range(8))


# --- Kriteria 1: Nonlinearity ---
H = (1 - 2 * PAR[X[:, None] & X[None, :]]).astype(np.int32)
MASK_ALL = np.arange(1, 256)
MASK_W2 = np.array([m for m in range(1, 256) if bin(m).count("1") == 2])


def walsh(S, masks=MASK_ALL):
    F = (1 - 2 * PAR[masks[:, None] & S[None, :].astype(np.int64)]).astype(np.int32)
    return F @ H


def nonlinearity(S):
    return int(128 - np.abs(walsh(S)).max() / 2)


# --- Kriteria 2: SAC ---
def sac_matrix(S):
    return np.array([BITS[S ^ S[X ^ (1 << i)]].mean(0) for i in range(8)])


def sac(S):
    return float(sac_matrix(S).mean())


# --- Kriteria 3: BIC-NL ---
def bic_nl(S):
    return int(128 - np.abs(walsh(S, MASK_W2)).max() / 2)


# --- Kriteria 4: BIC-SAC ---
PJ, PK = np.triu_indices(8, 1)


def bic_sac(S):
    vals = []
    for i in range(8):
        d = BITS[S ^ S[X ^ (1 << i)]]
        vals.append((d[:, PJ] ^ d[:, PK]).mean(0))
    return float(np.array(vals).mean())


# --- Kriteria 5: LAP ---
def lap(S):
    return float(np.abs(walsh(S)[:, 1:]).max() / 512)


# --- Kriteria 6: DAP ---
def dap(S):
    best = 0
    for dx in range(1, 256):
        best = max(best, np.bincount(S ^ S[X ^ dx], minlength=256).max())
    return float(best / 256)


def evaluate(S):
    S = np.asarray(S, dtype=np.uint8)
    return {"NL": nonlinearity(S), "SAC": sac(S), "BIC-NL": bic_nl(S),
            "BIC-SAC": bic_sac(S), "LAP": lap(S), "DAP": dap(S)}


def S_value(S):  # Eq.(9) paper: makin dekat 0 makin kuat
    return (abs(sac(S) - 0.5) + abs(bic_sac(S) - 0.5)) / 2


TARGET = {"NL": 112, "SAC": 0.50073, "BIC-NL": 112, "BIC-SAC": 0.50237,
          "LAP": 0.0625, "DAP": 0.015625}
TARGET_S = (abs(0.50073 - .5) + abs(0.50237 - .5)) / 2


@st.cache_data
def eval_references():
    return evaluate(SBOX_AES), evaluate(SBOX44_PAPER)


# =====================================================================
# B. MACHINE LEARNING: KNN + GENETIC ALGORITHM
# =====================================================================
def rank_gf2(K):
    rows = [int("".join(map(str, r)), 2) for r in K]
    rk = 0
    for bit in range(7, -1, -1):
        piv = next((i for i in range(rk, 8) if (rows[i] >> bit) & 1), None)
        if piv is None:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        for i in range(8):
            if i != rk and (rows[i] >> bit) & 1:
                rows[i] ^= rows[rk]
        rk += 1
    return rk


def invertible(K):
    return rank_gf2(K) == 8


def rand_K(rng):
    while True:
        K = rng.integers(0, 2, (8, 8)).astype(np.uint8)
        if invertible(K):
            return K


@st.cache_resource
def build_sac_mask():
    sm = np.zeros(256)
    for m in range(1, 256):
        f = PAR[m & INV.astype(np.int64)]
        sm[m] = np.mean([(f != f[X ^ (1 << i)]).mean() for i in range(8)])
    return sm


SAC_MASK = build_sac_mask()


def row_masks(K):
    return [int("".join(map(str, r[::-1])), 2) for r in K]


def cand_features(K):
    m = row_masks(K)
    sac_v = np.mean([SAC_MASK[x] for x in m])
    bic_v = np.mean([SAC_MASK[m[j] ^ m[k]] for j, k in zip(PJ, PK)])
    return [112, abs(sac_v - .5), 112, abs(bic_v - .5)]


# --- Dataset latih KNN: S-box dari paper ---
LIT = [
    (2, 110.5, 0.51001, 103, 0.496652, 26.513358),
    (3, 112, 0.501465, 112, 0.502999, 16.00446),
    (4, 107.5, 0.500732, 104.428571, 0.502441, 28.324602),
    (5, 107, 0.50415, 104, 0.50272, 29.00687),
    (6, 110.25, 0.492431, 110.14286, 0.500627, 19.615339),
    (7, 112, 0.500488, 112, 0.505162, 16.00565),
    (8, 103.75, 0.500488, 103, 0.503488, 33.253976),
    (9, 104.25, 0.508789, 103.928571, 0.500698, 31.830915),
    (10, 107.25, 0.500244, 104.428571, 0.500558, 28.322231),
    (11, 111.75, 0.50293, 111.571428, 0.502651, 16.684152),
    (12, 110.75, 0.498535, 104, 0.50014, 25.394462),
    (13, 105.25, 0.50708, 102.714286, 0.503907, 32.046701),
    (14, 106.75, 0.499512, 105.071429, 0.504255, 28.183315),
    (15, 109.75, 0.508057, 100.642857, 0.492536, 29.622663),
    (16, 108.5, 0.504639, 108.642857, 0.504046, 22.865827),
    (17, 107, 0.5005, 103.07, 0.4962, 29.9343),
    (18, 111.5, 0.509521, 103.928571, 0.498605, 20.582345),
    (19, 110, 0.503418, 103.5, 0.504674, 26.508092),
    (23, 104.75, 0.499023, 103.285714, 0.498326, 31.966936),
    (24, 111.5, 0.502197, 110.285714, 0.506557, 18.22304),
    (25, 112, 0.504883, 112, 0.504604, 16.009487),
    (26, 108.5, 0.499512, 103.857143, 0.501604, 27.644949),
    (27, 103, 0.498779, 103.5, 0.499023, 33.502198),
    (28, 102.75, 0.499268, 103.071429, 0.502023, 34.181326),
    (29, 104, 0.506104, 104.0714, 0.500279, 31.934954),
    (30, 105.25, 0.535156, 103.214286, 0.50851, 31.579381),
    (31, 103.5, 0.506836, 103.4286, 0.500349, 33.078613),
    (32, 106, 0.49707, 103.5714, 0.504116, 30.435617),
    (33, 108.5, 0.499756, 103.2143, 0.506417, 28.292376),
    (34, 104.5, 0.5, 102.857143, 0.498535, 32.644322),
    (35, 100.8, 0.480469, 102.5, 0.493234, 36.776297),
    (36, 106.5, 0.500977, 104.0714, 0.500488, 29.430036),
    (37, 106.8, 0.502197, 103.9286, 0.496164, 29.327462),
    (38, 107.5, 0.49707, 105.7143, 0.49714, 26.791504),
    (39, 107, 0.508057, 105.9286, 0.500558, 27.080043),
    (40, 108, 0.514404, 102.8571, 0.506278, 29.163539),
]


@st.cache_resource
def build_knn():
    lit = pd.DataFrame(LIT, columns=["Ref", "NL", "SAC", "BIC-NL", "BIC-SAC", "SV (tabel paper)"])
    lit["SV (hitung ulang)"] = ((120 - lit["NL"]) + (0.5 - lit["SAC"]).abs()
                                + (120 - lit["BIC-NL"]) + (0.5 - lit["BIC-SAC"]).abs())
    X_lit = np.column_stack([lit["NL"], (lit["SAC"] - .5).abs(),
                             lit["BIC-NL"], (lit["BIC-SAC"] - .5).abs()])
    y_lit = lit["SV (hitung ulang)"].values
    rows = []
    for k in (1, 2, 3, 4, 5):
        p = cross_val_predict(KNeighborsRegressor(n_neighbors=k, weights="distance"),
                              X_lit, y_lit, cv=LeaveOneOut())
        rows.append({"k": k, "MAE": mean_absolute_error(y_lit, p),
                     "Spearman": spearmanr(p, y_lit)[0]})
    knn_tbl = pd.DataFrame(rows)
    best_k = int(knn_tbl.sort_values("MAE").iloc[0]["k"])
    knn = KNeighborsRegressor(n_neighbors=best_k, weights="distance").fit(X_lit, y_lit)
    p_loo = cross_val_predict(KNeighborsRegressor(n_neighbors=best_k, weights="distance"),
                              X_lit, y_lit, cv=LeaveOneOut())
    return {"lit": lit, "X_lit": X_lit, "y_lit": y_lit, "knn_tbl": knn_tbl,
            "best_k": best_k, "knn": knn, "p_loo": p_loo}


def run_knn_ga(knn, seed=1, pop_size=40, n_offspring=300, n_eval=210,
               max_gen=100, stop_at=0.00015, progress_cb=None):
    rng = np.random.default_rng(seed)
    cache, hist = {}, []

    def true_fit(K):
        key = K.tobytes()
        if key not in cache:
            cache[key] = S_value(make_sbox(K))
        return cache[key]

    pop = [rand_K(rng) for _ in range(pop_size)]
    for g in range(max_gen):
        fs = np.array([true_fit(K) for K in pop])
        order = np.argsort(fs)
        pop = [pop[i] for i in order]
        fs = fs[order]
        hist.append(float(fs[0]))
        if progress_cb:
            progress_cb(g, max_gen, fs[0], len(cache))
        if fs[0] <= stop_at:
            S = make_sbox(pop[0])
            if nonlinearity(S) == 112 and bic_nl(S) == 112:
                break
        kids = []
        while len(kids) < n_offspring:
            i = min(rng.integers(0, pop_size, 3))
            j = min(rng.integers(0, pop_size, 3))
            m = rng.integers(0, 2, 8).astype(bool)
            child = np.where(m[:, None], pop[i], pop[j]).astype(np.uint8)
            for _ in range(rng.integers(1, 4)):
                child[rng.integers(8), rng.integers(8)] ^= 1
            if invertible(child):
                kids.append(child)
        pred = knn.predict(np.array([cand_features(K) for K in kids]))
        pred = pred + rng.random(len(pred)) * 1e-9
        cand = [kids[i] for i in np.argsort(pred)[:n_eval]]
        cand.sort(key=true_fit)
        pop = pop[:6] + cand[: pop_size - 6]
    return pop[0], hist, len(cache)


# =====================================================================
# C. AES-128 DENGAN S-BOX YANG DAPAT DIGANTI
# =====================================================================
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
SHIFT = np.array([r + 4 * ((c + r) % 4) for c in range(4) for r in range(4)])
ISHIFT = np.argsort(SHIFT)


class AES128:
    def __init__(self, key16, sbox):
        self.S = np.asarray(sbox, dtype=np.uint8)
        assert is_bijective(self.S), "S-box harus bijektif"
        self.IS = np.zeros(256, np.uint8)
        self.IS[self.S] = np.arange(256)
        self.rk = self._expand(np.frombuffer(key16, dtype=np.uint8))

    def _expand(self, key):
        w = [key[4 * i:4 * i + 4].copy() for i in range(4)]
        for i in range(4, 44):
            t = w[i - 1].copy()
            if i % 4 == 0:
                t = self.S[np.roll(t, -1)]
                t[0] ^= RCON[i // 4 - 1]
            w.append(w[i - 4] ^ t)
        return np.array([np.concatenate(w[4 * r:4 * r + 4]) for r in range(11)], dtype=np.uint8)

    @staticmethod
    def _mix(s, m):
        s = s.reshape(-1, 4, 4)
        a0, a1, a2, a3 = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        if m == "enc":
            o = [MUL[2][a0] ^ MUL[3][a1] ^ a2 ^ a3, a0 ^ MUL[2][a1] ^ MUL[3][a2] ^ a3,
                 a0 ^ a1 ^ MUL[2][a2] ^ MUL[3][a3], MUL[3][a0] ^ a1 ^ a2 ^ MUL[2][a3]]
        else:
            o = [MUL[14][a0] ^ MUL[11][a1] ^ MUL[13][a2] ^ MUL[9][a3],
                 MUL[9][a0] ^ MUL[14][a1] ^ MUL[11][a2] ^ MUL[13][a3],
                 MUL[13][a0] ^ MUL[9][a1] ^ MUL[14][a2] ^ MUL[11][a3],
                 MUL[11][a0] ^ MUL[13][a1] ^ MUL[9][a2] ^ MUL[14][a3]]
        return np.stack(o, -1).reshape(-1, 16)

    def enc_blocks(self, B):
        s = B ^ self.rk[0]
        for r in range(1, 10):
            s = self._mix(self.S[s][:, SHIFT], "enc") ^ self.rk[r]
        return self.S[s][:, SHIFT] ^ self.rk[10]

    def dec_blocks(self, B):
        s = self.IS[(B ^ self.rk[10])[:, ISHIFT]]
        for r in range(9, 0, -1):
            s = self.IS[self._mix(s ^ self.rk[r], "dec")[:, ISHIFT]]
        return s ^ self.rk[0]


def pad(b):
    n = 16 - len(b) % 16
    return b + bytes([n]) * n


def unpad(b):
    return b[:-b[-1]]


def encrypt(aes, data, iv, mode="CBC"):
    blocks = np.frombuffer(pad(data), dtype=np.uint8).reshape(-1, 16)
    if mode == "ECB":
        return aes.enc_blocks(blocks).tobytes()
    out = np.empty_like(blocks)
    prev = np.frombuffer(iv, dtype=np.uint8)[None, :]
    for i in range(len(blocks)):
        prev = aes.enc_blocks(blocks[i:i + 1] ^ prev)
        out[i] = prev[0]
    return out.tobytes()


def decrypt(aes, ct, iv, mode="CBC"):
    c = np.frombuffer(ct, dtype=np.uint8).reshape(-1, 16)
    p = aes.dec_blocks(c)
    if mode == "CBC":
        p ^= np.vstack([np.frombuffer(iv, dtype=np.uint8)[None, :], c[:-1]])
    return unpad(p.tobytes())


def validate_aes(sbox_new):
    a = AES128(bytes(range(16)), SBOX_AES)
    ct = a.enc_blocks(np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"),
                                    np.uint8)[None, :])
    ok_fips = ct.tobytes().hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    b = AES128(bytes(range(16)), sbox_new)
    p = np.frombuffer(bytes(range(16)), np.uint8)[None, :]
    ok_new = b.dec_blocks(b.enc_blocks(p)).tobytes() == p.tobytes()
    return ok_fips, ok_new


# =====================================================================
# E. FUNGSI PENGUJIAN
# =====================================================================
CHI_CRIT = 293.25
UACI_IDEAL = 33.4635
NPCR_IDEAL = 100.0
LABELS = ("AES asli", "S-box baru")


def entropy(arr):
    p = np.bincount(arr.ravel(), minlength=256) / arr.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def uaci(c1, c2):
    return float((np.abs(c1.astype(np.int16) - c2.astype(np.int16)) / 255).mean() * 100)


def npcr(c1, c2):
    return float((c1 != c2).mean() * 100)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def sbox_to_df(S):
    return pd.DataFrame(np.asarray(S).reshape(16, 16))


# =====================================================================
# TAMPILAN STREAMLIT
# =====================================================================
st.title("S-box Baru (KNN + Genetic Algorithm) & Enkripsi Gambar AES-128")
st.caption("Kelompok 10 - alur: (1) bangun S-box baru, (2) enkripsi gambar, "
           "(3) pengujian, (4) dekripsi & ringkasan.")

tab1, tab2, tab3, tab4 = st.tabs(["1. S-box & KNN-GA", "2. Enkripsi Gambar",
                                  "3. Pengujian", "4. Dekripsi & Ringkasan"])

# ---------------------------------------------------------------------
# TAB 1: S-box
# ---------------------------------------------------------------------
with tab1:
    st.header("A. S-box AES dan S-box44 (paper)")
    ev_aes, ev_44 = eval_references()
    c1, c2 = st.columns(2)
    c1.write(f"**AES** -> bijektif: {is_bijective(SBOX_AES)} | balance: {is_balanced(SBOX_AES)}")
    c2.write(f"**S-box44** -> bijektif: {is_bijective(SBOX44_PAPER)} | balance: {is_balanced(SBOX44_PAPER)}")
    st.dataframe(pd.DataFrame({"Target S-box44 (paper)": TARGET,
                               "S-box44 (dihitung)": ev_44,
                               "AES (dihitung)": ev_aes}).round(5))

    st.header("B. KNN dari S-box literatur")
    kn = build_knn()
    knn, lit = kn["knn"], kn["lit"]
    st.write(f"Jumlah data latih: **{len(lit)}** S-box dari literatur | "
             f"k terbaik (LOO, MAE terkecil) = **{kn['best_k']}**")
    with st.expander("Lihat dataset literatur & hasil pemilihan k"):
        st.dataframe(lit.round(5))
        st.dataframe(kn["knn_tbl"].round(4))
    fig, ax = plt.subplots(figsize=(5, 4))
    y_lit, p_loo = kn["y_lit"], kn["p_loo"]
    ax.scatter(y_lit, p_loo, s=14)
    ax.plot([y_lit.min(), y_lit.max()], [y_lit.min(), y_lit.max()], "r--", lw=1)
    ax.set_xlabel("SV sebenarnya")
    ax.set_ylabel("SV prediksi KNN (LOO)")
    ax.set_title(f"KNN k={kn['best_k']} | Spearman={spearmanr(p_loo, y_lit)[0]:.2f}")
    show_fig(fig)

    st.header("C. Jalankan Genetic Algorithm (disaring KNN)")
    g1, g2, g3 = st.columns(3)
    seed = g1.number_input("Seed", 0, 9999, 1)
    pop_size = g2.number_input("Ukuran populasi", 10, 100, 40)
    max_gen = g3.number_input("Maksimum generasi", 5, 300, 100)

    if st.button("Jalankan KNN-GA", type="primary"):
        bar = st.progress(0.0)
        info = st.empty()

        def cb(g, mg, best, n_true):
            bar.progress(min((g + 1) / mg, 1.0))
            info.write(f"Generasi {g} | S terbaik = {best:.6f} | evaluasi sungguhan = {n_true}")

        t0 = time.time()
        K_new, hist, n_true = run_knn_ga(knn, seed=int(seed), pop_size=int(pop_size),
                                         max_gen=int(max_gen), progress_cb=cb)
        elapsed = time.time() - t0
        S_new = make_sbox(K_new)
        new = evaluate(S_new)
        ok = {"NL": new["NL"] >= TARGET["NL"],
              "SAC": abs(new["SAC"] - .5) <= abs(TARGET["SAC"] - .5),
              "BIC-NL": new["BIC-NL"] >= TARGET["BIC-NL"],
              "BIC-SAC": abs(new["BIC-SAC"] - .5) <= abs(TARGET["BIC-SAC"] - .5),
              "LAP": new["LAP"] <= TARGET["LAP"],
              "DAP": new["DAP"] <= TARGET["DAP"]}
        fallback = not all(ok.values())
        raw_S, raw_new, raw_ok = S_new, new, ok
        if fallback:  # cadangan: pakai S-box44 dari paper
            S_new = SBOX44_PAPER
        st.session_state["ga"] = {
            "K": K_new, "hist": hist, "n_true": n_true, "elapsed": elapsed,
            "raw_new": raw_new, "ok": raw_ok, "fallback": fallback,
            "sbox": S_new, "S_raw_value": S_value(raw_S)}
        # hasil S-box baru berubah -> hasil enkripsi lama tidak valid lagi
        st.session_state.pop("RES", None)
        bar.empty()
        info.empty()

    ga = st.session_state.get("ga")
    if ga is None:
        st.info("Klik **Jalankan KNN-GA** untuk menghasilkan S-box baru "
                "(dibutuhkan sebelum enkripsi gambar).")
    else:
        SBOX_NEW = ga["sbox"]
        st.success(f"Selesai {ga['elapsed']:.1f} dtk | evaluasi sungguhan: {ga['n_true']} | "
                   f"S akhir = {ga['S_raw_value']:.6f} (target <= {TARGET_S:.5f})")
        st.write("Matriks affine hasil KNN-GA:")
        st.dataframe(pd.DataFrame(ga["K"]))

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(ga["hist"], marker="o")
        ax.axhline(TARGET_S, color="r", ls="--", label="S-box44 (0,00155)")
        ax.set_xlabel("Generasi"); ax.set_ylabel("S terbaik")
        ax.set_title("Kurva pembelajaran KNN-GA"); ax.legend()
        show_fig(fig)

        st.subheader("Uji 6 kriteria S-box hasil")
        res = pd.DataFrame({"Target S-box44": TARGET, "AES": ev_aes,
                            "S-box hasil KNN-GA": ga["raw_new"]})
        res["Memenuhi target?"] = pd.Series(ga["ok"]).map({True: "YA", False: "TIDAK"})
        st.dataframe(res.round(6))
        if ga["fallback"]:
            st.warning("Target belum terpenuhi -> **S-box44 dari paper dipakai sebagai cadangan** "
                       "untuk enkripsi. Coba ganti seed / tambah generasi lalu jalankan lagi.")
        else:
            st.success("Semua kriteria terpenuhi. S-box hasil KNN-GA dipakai untuk enkripsi.")

        st.subheader("Validasi dengan KNN")
        ev = evaluate(SBOX_NEW)
        f_new = np.array([[ev["NL"], abs(ev["SAC"] - .5), ev["BIC-NL"], abs(ev["BIC-SAC"] - .5)]])
        sv_true = ((120 - ev["NL"]) + abs(ev["SAC"] - .5)
                   + (120 - ev["BIC-NL"]) + abs(ev["BIC-SAC"] - .5))
        st.write(f"SV sebenarnya (Eq. 20): **{sv_true:.5f}** | "
                 f"SV prediksi KNN: **{knn.predict(f_new)[0]:.5f}**")
        n_nb = min(3, len(lit))
        _, idx = knn.kneighbors(f_new, n_neighbors=n_nb)
        st.write("3 S-box literatur paling mirip:")
        st.dataframe(lit.iloc[idx[0]][["Ref", "NL", "SAC", "BIC-NL", "BIC-SAC",
                                       "SV (hitung ulang)"]].round(5))
        rank = int((lit["SV (hitung ulang)"] < sv_true).sum()) + 1
        st.write(f"Peringkat SV S-box hasil: **{rank} dari {len(lit) + 1}** | "
                 f"selisih dengan literatur terbaik "
                 f"({lit['SV (hitung ulang)'].min():.5f}): "
                 f"{sv_true - lit['SV (hitung ulang)'].min():+.5f}")

        st.subheader("S-box baru (16x16, desimal)")
        df_sb = sbox_to_df(SBOX_NEW)
        st.dataframe(df_sb)
        st.download_button("Unduh sbox_baru.csv",
                           df_sb.to_csv(header=False, index=False).encode(),
                           file_name="sbox_baru.csv", mime="text/csv")

        ok_fips, ok_new = validate_aes(SBOX_NEW)
        st.write(f"Validasi AES: vektor uji FIPS-197 {'OK' if ok_fips else 'GAGAL'} | "
                 f"S-box baru enkripsi->dekripsi {'OK' if ok_new else 'GAGAL'}")

# ---------------------------------------------------------------------
# TAB 2: Enkripsi
# ---------------------------------------------------------------------
with tab2:
    st.header("D. Unggah gambar & enkripsi")
    ga = st.session_state.get("ga")
    if ga is None:
        st.warning("Buat S-box baru dulu di tab **1. S-box & KNN-GA**.")
    else:
        SBOX_NEW = ga["sbox"]
        p1, p2, p3 = st.columns(3)
        MODE = p1.selectbox("Mode operasi", ["CBC", "ECB"],
                            help="CBC disarankan (pola gambar tidak bocor)")
        MAX_SIDE = p2.slider("Sisi terpanjang gambar (px)", 32, 256, 128, 32,
                             help="Makin kecil makin cepat")
        PASSWORD = p3.text_input("Password (kunci AES-128)", "kunci-rahasia")
        files_up = st.file_uploader("Unggah gambar (PNG/JPG), boleh lebih dari satu",
                                    type=["png", "jpg", "jpeg"], accept_multiple_files=True)

        if st.button("Enkripsi", type="primary", disabled=not files_up):
            KEY = hashlib.sha256(PASSWORD.encode()).digest()[:16]
            IV = hashlib.sha256(b"iv-" + PASSWORD.encode()).digest()[:16]
            RES = {}
            for f in files_up:
                img = Image.open(f).convert("RGB")
                img.thumbnail((MAX_SIDE, MAX_SIDE))
                P = np.array(img, dtype=np.uint8)
                data = P.tobytes()
                P2 = P.copy()
                P2[0, 0, 0] ^= 1          # ubah 1 bit untuk UACI/NPCR
                RES[f.name] = {"P": P}
                for label, sb in [("AES asli", SBOX_AES), ("S-box baru", SBOX_NEW)]:
                    with st.spinner(f"Mengenkripsi {f.name} | {label} ..."):
                        aes = AES128(KEY, sb)
                        t0 = time.time()
                        ct = encrypt(aes, data, IV, MODE)
                        ct2 = encrypt(aes, P2.tobytes(), IV, MODE)
                        RES[f.name][label] = {
                            "ct": ct,
                            "C": np.frombuffer(ct[:len(data)], np.uint8).reshape(P.shape),
                            "C2": np.frombuffer(ct2[:len(data)], np.uint8).reshape(P.shape),
                            "t": time.time() - t0}
            st.session_state["RES"] = RES
            st.session_state["cfg"] = {"KEY": KEY, "IV": IV, "MODE": MODE}
            st.success("Enkripsi selesai. Lanjut ke tab Pengujian / Dekripsi.")

        RES = st.session_state.get("RES")
        if RES:
            for name, r in RES.items():
                st.subheader(name)
                cols = st.columns(3)
                cols[0].image(r["P"], caption="Asli", width="stretch")
                cols[1].image(r["AES asli"]["C"], caption="Cipher - AES asli",
                              width="stretch")
                cols[2].image(r["S-box baru"]["C"], caption="Cipher - S-box baru",
                              width="stretch")

# ---------------------------------------------------------------------
# TAB 3: Pengujian
# ---------------------------------------------------------------------
with tab3:
    st.header("E. Pengujian hasil enkripsi")
    RES = st.session_state.get("RES")
    if not RES:
        st.warning("Enkripsi gambar dulu di tab **2. Enkripsi Gambar**.")
    else:
        t_h, t_e, t_u, t_n = st.tabs(["Histogram", "Entropi", "UACI", "NPCR"])

        with t_h:
            st.caption("Cipher yang baik berhistogram hampir seragam (datar).")
            hist_rows = []
            for name, r in RES.items():
                fig, ax = plt.subplots(1, 3, figsize=(16, 3.6))
                for a, (t, arr) in zip(ax, [("Histogram gambar asli", r["P"]),
                                            ("Histogram cipher - AES asli", r["AES asli"]["C"]),
                                            ("Histogram cipher - S-box baru", r["S-box baru"]["C"])]):
                    for ch, col in enumerate("rgb"):
                        a.hist(arr[..., ch].ravel(), bins=256, range=(0, 255), color=col, alpha=.5)
                    a.axhline(arr[..., 0].size / 256, color="k", ls="--", lw=1)
                    a.set_title(t); a.set_xlim(0, 255)
                fig.suptitle(name); fig.tight_layout()
                show_fig(fig)
                for label in LABELS:
                    C = r[label]["C"]
                    cnt = np.bincount(C.ravel(), minlength=256)
                    exp = C.size / 256
                    chi = float(((cnt - exp) ** 2 / exp).sum())
                    hist_rows.append({"Gambar": name, "S-box": label, "Chi-square": chi,
                                      "Seragam (chi2 < 293,25)?": "YA" if chi < CHI_CRIT else "TIDAK"})
            st.dataframe(pd.DataFrame(hist_rows).round(2))

        with t_e:
            st.caption("Ideal = 8")
            ent_rows = []
            for name, r in RES.items():
                ent_rows.append({"Gambar": name, "Citra": "Asli", "Entropi": entropy(r["P"]),
                                 **{c: entropy(r["P"][..., i]) for i, c in enumerate("RGB")}})
                for label in LABELS:
                    C = r[label]["C"]
                    ent_rows.append({"Gambar": name, "Citra": f"Cipher {label}",
                                     "Entropi": entropy(C),
                                     **{c: entropy(C[..., i]) for i, c in enumerate("RGB")}})
            ent = pd.DataFrame(ent_rows)
            ent["Selisih dari 8"] = (8 - ent["Entropi"]).abs()
            st.dataframe(ent.round(5))
            e = ent[ent["Citra"] != "Asli"]
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.bar([f"{g}\n{c.replace('Cipher ', '')}" for g, c in zip(e["Gambar"], e["Citra"])],
                   e["Entropi"])
            ax.axhline(8, color="r", ls="--", label="Ideal = 8")
            ax.set_ylim(7.5, 8.01); ax.legend(); ax.set_title("Entropi cipher")
            show_fig(fig)

        with t_u:
            st.caption("Ideal ~ 33,46%")
            rows_u = []
            for name, r in RES.items():
                for label in LABELS:
                    u = uaci(r[label]["C"], r[label]["C2"])
                    rows_u.append({"Gambar": name, "S-box": label, "UACI (%)": u,
                                   "Selisih dari 33,46": abs(u - UACI_IDEAL)})
            uaci_df = pd.DataFrame(rows_u)
            st.dataframe(uaci_df.round(5))
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.bar([f"{g}\n{s}" for g, s in zip(uaci_df["Gambar"], uaci_df["S-box"])],
                   uaci_df["UACI (%)"])
            ax.axhline(UACI_IDEAL, color="r", ls="--", label="Ideal ~ 33,46%")
            ax.set_ylim(30, 37); ax.legend(); ax.set_title("UACI")
            show_fig(fig)

        with t_n:
            st.caption("Ideal = 100%")
            rows_n = []
            for name, r in RES.items():
                for label in LABELS:
                    n = npcr(r[label]["C"], r[label]["C2"])
                    rows_n.append({"Gambar": name, "S-box": label, "NPCR (%)": n,
                                   "Selisih dari 100": abs(n - NPCR_IDEAL)})
            npcr_df = pd.DataFrame(rows_n)
            st.dataframe(npcr_df.round(5))
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.bar([f"{g}\n{s}" for g, s in zip(npcr_df["Gambar"], npcr_df["S-box"])],
                   npcr_df["NPCR (%)"])
            ax.axhline(NPCR_IDEAL, color="r", ls="--", label="Ideal = 100%")
            ax.set_ylim(98, 100.2); ax.legend(); ax.set_title("NPCR")
            show_fig(fig)

# ---------------------------------------------------------------------
# TAB 4: Dekripsi & ringkasan
# ---------------------------------------------------------------------
with tab4:
    st.header("F. Dekripsi & ringkasan")
    RES = st.session_state.get("RES")
    ga = st.session_state.get("ga")
    cfg = st.session_state.get("cfg")
    if not RES or not ga or not cfg:
        st.warning("Enkripsi gambar dulu di tab **2. Enkripsi Gambar**.")
    else:
        SBOX_NEW = ga["sbox"]
        KEY, IV, MODE = cfg["KEY"], cfg["IV"], cfg["MODE"]
        dec_rows = []
        for name, r in RES.items():
            cols = st.columns(3)
            cols[0].image(r["P"], caption="Asli", width="stretch")
            cols[1].image(r["S-box baru"]["C"], caption="Cipher (S-box baru)",
                          width="stretch")
            for label, sb in [("AES asli", SBOX_AES), ("S-box baru", SBOX_NEW)]:
                dec = np.frombuffer(decrypt(AES128(KEY, sb), r[label]["ct"], IV, MODE),
                                    np.uint8).reshape(r["P"].shape)
                dec_rows.append({"Gambar": name, "S-box": label,
                                 "Dekripsi identik dgn asli?": bool(np.array_equal(dec, r["P"]))})
                if label == "S-box baru":
                    cols[2].image(dec, caption="Hasil dekripsi (S-box baru)",
                                  width="stretch")
        st.subheader("Hasil dekripsi")
        st.dataframe(pd.DataFrame(dec_rows))

        st.subheader("Ringkasan semua pengujian")
        summary = []
        for name, r in RES.items():
            for label in LABELS:
                C, C2 = r[label]["C"], r[label]["C2"]
                summary.append({"Gambar": name, "S-box": label, "Entropi (->8)": entropy(C),
                                "UACI % (->33,46)": uaci(C, C2), "NPCR % (->100)": npcr(C, C2)})
        summary = pd.DataFrame(summary)
        st.dataframe(summary.round(5))
        st.download_button("Unduh hasil_pengujian_citra.csv",
                           summary.to_csv(index=False).encode(),
                           file_name="hasil_pengujian_citra.csv", mime="text/csv")