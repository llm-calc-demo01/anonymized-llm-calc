import numpy as np
import streamlit as st

st.title("Anonymized Calculator Demo")

def simulate_mean_and_range(llm_sens, llm_spec, model_sens, model_spec, n_sim, population, prevalence=0.1):
    n_pos = int(population * prevalence)
    n_neg = population - n_pos
    est_sens, est_spec = [], []
    pos_idx = np.arange(n_pos)
    neg_idx = np.arange(n_pos, n_pos+n_neg)

    for _ in range(n_sim):
        # true labels
        # LLM labels
        llm_labels = np.zeros(population, dtype=int)
        llm_tp = np.random.choice(pos_idx, int(llm_sens * n_pos), replace=False) if n_pos>0 else []
        llm_fp = np.random.choice(neg_idx, int((1-llm_spec) * n_neg), replace=False) if n_neg>0 else []
        llm_labels[llm_tp] = 1; llm_labels[llm_fp] = 1

        # Model labels
        model_labels = np.zeros(population, dtype=int)
        model_tp = np.random.choice(pos_idx, int(model_sens * n_pos), replace=False) if n_pos>0 else []
        model_fp = np.random.choice(neg_idx, int((1-model_spec) * n_neg), replace=False) if n_neg>0 else []
        model_labels[model_tp] = 1; model_labels[model_fp] = 1

        llm_pos = np.where(llm_labels==1)[0]; llm_neg = np.where(llm_labels==0)[0]
        sens = np.mean(model_labels[llm_pos]==1) if len(llm_pos)>0 else np.nan
        spec = np.mean(model_labels[llm_neg]==0) if len(llm_neg)>0 else np.nan
        est_sens.append(sens); est_spec.append(spec)

    return (np.nanmean(est_sens), np.nanmin(est_sens), np.nanmax(est_sens)), \
           (np.nanmean(est_spec), np.nanmin(est_spec), np.nanmax(est_spec))

def compute_uncertainty_range(model_sens, model_spec, llm_sens, llm_spec, prevalence=0.1, population=10000):
    P = population * prevalence
    N = population * (1 - prevalence)
    TP_llm = llm_sens * P; FN_llm = P - TP_llm
    TN_llm = llm_spec * N; FP_llm = N - TN_llm
    TP_m = model_sens * P; FN_m = P - TP_m
    TN_m = model_spec * N; FP_m = N - TN_m
    total_pos_llm = TP_llm + FP_llm
    total_neg_llm = TN_llm + FN_llm
    best_TP = min(TP_m, TP_llm) + min(FP_m, FP_llm)
    worst_TP = TP_m - FN_llm
    best_sens = (best_TP / total_pos_llm) if total_pos_llm>0 else 0
    worst_sens = (worst_TP / total_pos_llm) if total_pos_llm>0 else 0
    best_TN = min(TN_m, TN_llm) + min(FN_m, FN_llm)
    worst_TN = TN_m - FP_llm
    best_spec = (best_TN / total_neg_llm) if total_neg_llm>0 else 0
    worst_spec = (worst_TN / total_neg_llm) if total_neg_llm>0 else 0
    return (worst_sens*100, best_sens*100), (worst_spec*100, best_spec*100)

# UI
col1, col2 = st.columns(2)
with col1:
    population = st.number_input("Population", min_value=10, value=10000, step=10)
    prevalence = st.number_input("Prevalence (0-1)", min_value=0.0, max_value=1.0, value=0.10, step=0.01)
    n_sim = st.number_input("Monte Carlo simulations", min_value=100, value=2000, step=100)
with col2:
    llm_sens = st.number_input("LLM sensitivity (0-1)", 0.0, 1.0, 0.95, 0.01)
    llm_spec = st.number_input("LLM specificity (0-1)", 0.0, 1.0, 0.95, 0.01)
    model_sens = st.number_input("Model sensitivity (0-1)", 0.0, 1.0, 0.98, 0.01)
    model_spec = st.number_input("Model specificity (0-1)", 0.0, 1.0, 0.98, 0.01)

if st.button("Run"):
    mc_sens, mc_spec = simulate_mean_and_range(llm_sens, llm_spec, model_sens, model_spec, int(n_sim), int(population), float(prevalence))
    rng_sens, rng_spec = compute_uncertainty_range(model_sens, model_spec, llm_sens, llm_spec, float(prevalence), int(population))
    st.subheader("Worst/Best (theoretical)")
    st.json({"Sensitivity %":{"worst":rng_sens[0],"best":rng_sens[1]},
             "Specificity %":{"worst":rng_spec[0],"best":rng_spec[1]}})
    st.subheader("Monte Carlo (vs LLM)")
    st.json({"Sensitivity %":{"mean":mc_sens[0]*100,"min":mc_sens[1]*100,"max":mc_sens[2]*100},
             "Specificity %":{"mean":mc_spec[0]*100,"min":mc_spec[1]*100,"max":mc_spec[2]*100}})
