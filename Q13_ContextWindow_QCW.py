#!/usr/bin/env python3
"""
Q13 Context Window — tehnika: Quantum Context Window (QCW)
(čisto kvantno: superpozicija više konteksta / prozora preko aux registra).

Arhitektura:
  - Iz CELOG CSV-a (|CSV| = N) uzima se M = 2^m log-spaced tail-prozora:
        W_i = max(N_NUMBERS, round(N · 2^{-i})),  i = 0..M-1.
  - Za svaki prozor i: |ψ_{W_i}⟩ = amplitude-encoding freq_vector-a
    poslednjih W_i redova CSV-a (dim 2^nq).
  - Kvantno kolo nad (nq + m) qubit-a:
        1) H^⊗m na aux registru → uniformna superpozicija indeksa prozora.
        2) Za i = 0..M-1: multi-controlled StatePreparation(|ψ_{W_i}⟩)
           sa ctrl_state=i nad aux, targetuje state registar.
     Rezultat: |Ψ⟩ = (1/√M) Σ_i |i⟩_aux ⊗ |ψ_{W_i}⟩_state.
  - Egzaktni Statevector → marginala nad state registrom
        p[k] = (1/M) Σ_i |ψ_{W_i}[k]|² → bias_39 → NEXT (TOP-7).

Sve deterministički: seed=39; ceo CSV se koristi (tail-ovi su podskupovi, mešani u kvantnu superpoziciju).
Deterministička grid-optimizacija (nq, m) po meri cos(bias_39, freq_csv).

Okruženje: Python 3.11.13, qiskit 1.4.4, qiskit-machine-learning 0.8.3, macOS M1 (vidi README.md).
"""

from __future__ import annotations

import csv
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector

# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass

# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4600_k31.csv")
N_NUMBERS = 7
N_MAX = 39

GRID_NQ = (5, 6)
GRID_M = (1, 2, 3)


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def freq_vector(H: np.ndarray) -> np.ndarray:
    c = np.zeros(N_MAX, dtype=np.float64)
    for v in H.ravel():
        if 1 <= v <= N_MAX:
            c[int(v) - 1] += 1.0
    return c


def amp_from_freq(f: np.ndarray, nq: int) -> np.ndarray:
    dim = 2 ** nq
    edges = np.linspace(0, N_MAX, dim + 1, dtype=int)
    amp = np.array(
        [float(f[edges[i] : edges[i + 1]].mean()) if edges[i + 1] > edges[i] else 0.0 for i in range(dim)],
        dtype=np.float64,
    )
    amp = np.maximum(amp, 0.0)
    n2 = float(np.linalg.norm(amp))
    if n2 < 1e-18:
        amp = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
    else:
        amp = amp / n2
    return amp


# =========================
# Log-spaced tail prozori
# =========================
def window_sizes(n_rows: int, M: int) -> List[int]:
    sizes: List[int] = []
    for i in range(M):
        w = int(round(n_rows * (2 ** (-i))))
        w = max(N_NUMBERS, min(n_rows, w))
        sizes.append(w)
    return sizes


def window_amps(H: np.ndarray, nq: int, M: int) -> List[np.ndarray]:
    sizes = window_sizes(H.shape[0], M)
    out: List[np.ndarray] = []
    for w in sizes:
        tail = H[-w:]
        out.append(amp_from_freq(freq_vector(tail), nq))
    return out


# =========================
# Multi-controlled superpozicija prozora
# =========================
def build_qcw_state(nq: int, m: int, amps: List[np.ndarray]) -> Statevector:
    """|Ψ⟩ = (1/√M) Σ_i |i⟩_aux ⊗ |ψ_{W_i}⟩_state, preko H^⊗m + multi-ctrl SP."""
    M = 2 ** m
    state = QuantumRegister(nq, name="s")
    aux = QuantumRegister(m, name="a")
    qc = QuantumCircuit(state, aux)

    qc.h(aux)

    for i in range(M):
        sp = StatePreparation(amps[i].tolist())
        sp_ctrl = sp.control(num_ctrl_qubits=m, ctrl_state=i)
        qc.append(sp_ctrl, list(aux) + list(state))

    return Statevector(qc)


def qcw_state_probs(H: np.ndarray, nq: int, m: int) -> np.ndarray:
    M = 2 ** m
    amps = window_amps(H, nq, M)
    sv = build_qcw_state(nq, m, amps)
    p = np.abs(sv.data) ** 2

    # Qiskit little-endian: state registar (dodat prvi) → niži bitovi;
    # aux registar → viši bitovi. reshape(dim_a, dim_s) daje [aux][state].
    dim_s = 2 ** nq
    dim_a = 2 ** m
    mat = p.reshape(dim_a, dim_s)
    p_s = mat.sum(axis=0)
    s = float(p_s.sum())
    return p_s / s if s > 0 else p_s


# =========================
# Readout
# =========================
def bias_39(probs: np.ndarray, n_max: int = N_MAX) -> np.ndarray:
    b = np.zeros(n_max, dtype=np.float64)
    for idx, p in enumerate(probs):
        b[idx % n_max] += float(p)
    s = float(b.sum())
    return b / s if s > 0 else b


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pick_next_combination(probs: np.ndarray, k: int = N_NUMBERS, n_max: int = N_MAX) -> Tuple[int, ...]:
    b = bias_39(probs, n_max)
    order = np.argsort(-b, kind="stable")
    return tuple(sorted(int(o + 1) for o in order[:k]))


# =========================
# Determ. grid-optimizacija (nq, m) po meri cos(bias, freq_csv)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    s = float(f_csv.sum())
    f_csv_n = f_csv / s if s > 0 else np.ones(N_MAX) / N_MAX
    best = None
    for nq in GRID_NQ:
        for m in GRID_M:
            try:
                p = qcw_state_probs(H, nq, m)
                b = bias_39(p)
                score = cosine(b, f_csv_n)
            except Exception:
                continue
            key = (score, -nq, -m)
            if best is None or key > best[0]:
                best = (key, dict(nq=nq, m=m, score=float(score)))
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 1:
        print("premalo redova")
        return 1

    print("Q13 Context Window (QCW — superpozicija prozora): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED)

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2

    M_best = 2 ** best["m"]
    sizes_best = window_sizes(H.shape[0], M_best)
    print(
        "BEST hparam:",
        "nq=", best["nq"],
        "| m (aux):", best["m"],
        "| M (prozora):", M_best,
        "| W_i:", sizes_best,
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    p = qcw_state_probs(H, best["nq"], best["m"])
    pred = pick_next_combination(p)
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q13 Context Window (QCW — superpozicija prozora): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39
BEST hparam: nq= 5 | m (aux): 1 | M (prozora): 2 | W_i: [4600, 2300] | cos(bias, freq_csv): 0.899984
predikcija NEXT: (7, 9, 19, 22, 24, 28, 31)
"""



"""
Q13_ContextWindow_QCW.py — tehnika: Quantum Context Window (QCW).

Koncept:
Umesto jedne veličine konteksta, superpozicija M = 2^m različitih tail-prozora
(log-spaced: W_i = N · 2^{-i}). Ceo CSV učestvuje (najširi prozor = ceo CSV).

Kolo (nq + m qubit-a):
  H^⊗m na aux → uniformna superpozicija prozorskih indeksa.
  Za i = 0..M-1: multi-controlled StatePreparation(|ψ_{W_i}⟩) sa ctrl_state=i.
  Rezultat: |Ψ⟩ = (1/√M) Σ_i |i⟩_aux ⊗ |ψ_{W_i}⟩_state.
Marginala nad state registrom = (1/M) Σ_i |ψ_{W_i}|² → bias_39 → TOP-7 = NEXT.

Tehnike:
Amplitude encoding po prozoru (StatePreparation).
Uniformna kvantna superpozicija preko aux indeksa (H^⊗m).
Multi-controlled state prep sa ctrl_state (ekskluzivno po indeksu).
Egzaktni Statevector (bez uzorkovanja).
Deterministička grid-optimizacija (nq, m).

Prednosti:
Kvantna mešavina više konteksta bez klasične agregacije — sve u jednom kolu.
Koristi ceo CSV (najširi prozor = ceo CSV) i uvodi recency-aware ton.
Čisto kvantno: bez klasičnog treninga, bez softmax-a, bez hibrida.

Nedostaci:
Multi-ctrl SP je skupo — budžet drži nq ≤ 6, m ≤ 3 (do 8 prozora).
Marginala je linearna mešavina (nema interferencije između prozora jer je aux ortogonalna).
mod-39 readout meša stanja (dim 2^nq ≠ 39).
Log-spaced izbor W_i je deterministički heuristički; druge šeme bi davale drugi bias.
"""
