import numpy as np
import pandas as pd
from pathlib import Path
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.interpolate import pchip_interpolate

TDATA = np.array([0, 30, 60, 90, 120], dtype=float)

SUBJECT_COL = "subject"
G_COLS = ["G0", "G30", "G60", "G90", "G120"]
I_COLS = ["I0", "I30", "I60", "I90", "I120"]


def GI_ode_universal(t, y, p):
    Eg0 = 0.0118
    k = 0.4861
    BV = 7200
    b = 1553.6

    Mmax = 1
    alpha_M = 150
    kM = 2
    M = Mmax * y[0] ** kM / (alpha_M**kM + y[0] ** kM)

    OGTT_flux = (
        (int(t > 0) - int(t > p["t1"])) * t * p["a1"] / p["t1"]
        + (int(t > p["t1"]) - int(t > p["t2"]))
        * ((t - p["t2"]) * (p["a2"] - p["a1"]) / (p["t2"] - p["t1"]) + p["a2"])
        + (int(t > p["t2"]) - int(t > p["t3"]))
        * (t - p["t3"])
        * (p["a3"] - p["a2"])
        / (p["t3"] - p["t2"])
    )
    OGTT_rate = OGTT_flux

    hepa_bar = 15.443
    hepa_k = 0.27
    hepa_b = -3.54277
    hepa_max = hepa_bar / (hepa_k + p["si"]) + hepa_b

    alpha_max = 6
    alpha_k = 0.4
    alpha_b = -0.5
    alpha_HGP = alpha_max / (alpha_k + p["si"]) + alpha_b

    HGP_b = 0.104166
    HGP = hepa_max / (alpha_HGP + y[1] * p["hepasi"]) + HGP_b

    GF_bar = 4.45
    kGF = 16
    alpha_GF = 260
    shGF = -89
    GF_b = 1.78
    GF = (
        GF_bar * (y[0] - shGF) ** kGF / (alpha_GF**kGF + (y[0] - shGF) ** kGF)
    ) + GF_b

    ca_bar = 2
    kca = 4
    alpha_ca = 0.62
    ca_b = 0.07

    ci = (
        ca_bar
        * (M + p["gamma_bar"] * p["gamma"]) ** kca
        / (alpha_ca**kca + (M + p["gamma_bar"] * p["gamma"]) ** kca)
        + ca_b
    )

    cmd_factor = 150
    cmd_b = 0.0635
    cik = 4
    cialpha = 1
    cmd = cmd_factor * ci**cik / (cialpha**cik + ci**cik) + cmd_b

    k1 = 20
    km1 = 100
    r1 = 0.6
    rm1 = 1
    rm2 = 0.001

    r30 = 1.205
    rm3 = 0.0001
    u1 = 2000
    u2 = 3
    u3 = 0.02
    Kp2 = 2.3

    ts = 60
    unit_con = 0.00069444

    r2 = p["r20"] * ci / (ci + Kp2)
    r3 = p["sigma"] * GF * r30 * ci / (ci + Kp2)

    N1_C = km1 / (3 * k1 * cmd + rm1)
    N1_D = r1 / (3 * k1 * cmd + rm1)

    N2_E = 3 * k1 * cmd / (2 * k1 * cmd + km1)
    N2_F = 2 * km1 / (2 * k1 * cmd + km1)

    N3_L = 2 * k1 * cmd / (2 * km1 + k1 * cmd)
    N3_N = 3 * km1 / (2 * km1 + k1 * cmd)

    CN4 = k1 * cmd / (3 * km1 + u1)
    CN3 = N3_L / (1 - N3_N * CN4)
    CN2 = N2_E / (1 - N2_F * CN3)
    CN1 = N1_D / (1 - N1_C * CN2)

    N1 = CN1 * y[2]
    N2 = CN2 * N1
    N3 = CN3 * N2
    N4 = CN4 * N3
    NF = u1 * N4 / u2
    NR = (u2 / u3) * NF

    ISR = ts * 9 * (u3 * NR)

    dGdt = HGP + OGTT_rate - (Eg0 + unit_con * p["si"] * y[1]) * y[0]
    dIdt = b * ISR / BV - k * y[1]

    dN5dt = ts * (rm1 * CN1 * y[2] - (r1 + rm2) * y[2] + r2 * y[3])
    dN6dt = ts * (r3 + rm2 * y[2] - (rm3 + r2) * y[3])

    return [dGdt, dIdt, dN5dt, dN6dt]


def OGTT_cost_function_universal(theta0, theta1, data, costparams, odeparams):
    theta = np.array([theta0, theta1], dtype=float)
    odeparams = dict(odeparams)
    odeparams["sigma"] = theta[0]
    odeparams["si"] = theta[1]

    init = np.array(costparams["init"], dtype=float)
    options = {"method": "BDF", "rtol": 1e-5, "atol": 1e-7}
    odefun = lambda t, y: GI_ode_universal(t, y, odeparams)

    so = solve_ivp(odefun, (0, 1400), init, **options)
    if not so.success:
        return 1e12, 1e12, None, None

    init2 = so.y[:, -1]

    sol = solve_ivp(odefun, (0, 120), init2, **options)
    if not sol.success:
        return 1e12, 1e12, None, None

    t1 = np.asarray(sol.t)
    y1 = np.asarray(sol.y)

    try:
        Gpred = pchip_interpolate(t1, y1[0, :], data["t"])
        Ipred = pchip_interpolate(t1, y1[1, :], data["t"])
        Gsim = pchip_interpolate(t1, y1[0, :], TDATA)
        Isim = pchip_interpolate(t1, y1[1, :], TDATA)
    except Exception:
        return 1e12, 1e12, None, None

    S = np.sum(
        costparams["weights_G"] * (Gpred - data["G"]) ** 2
        + costparams["weights_I"] * (Ipred - data["I"]) ** 2
    )

    true_err = np.sum((Gpred - data["G"]) ** 2 + (Ipred - data["I"]) ** 2)
    return float(S), float(true_err), Gsim, Isim


def calculate_ogtt_indices_from_values(g_values, i_values):
    """
    Calculate conventional OGTT-derived indices.

    Parameters
    ----------
    g_values : array-like
        Glucose values at 0, 30, 60, 90, 120 min, in mg/dL.
    i_values : array-like
        Insulin/IRI values at 0, 30, 60, 90, 120 min, in μU/mL.

    Returns
    -------
    dict
        Matsuda index, insulinogenic index, oral DI variants, and AUCs.
    """
    g = np.asarray(g_values, dtype=float)
    i = np.asarray(i_values, dtype=float)
    t = TDATA.astype(float)

    out = {
        "Matsuda_index": np.nan,
        "Insulinogenic_index": np.nan,
        "Insulinogenic_index_x_Matsuda_index": np.nan,
        "Insulinogenic_index_x_1_over_fasting_IRI": np.nan,
        "AUC_Glucose_0_120": np.nan,
        "AUC_IRI_0_120": np.nan,
        "AUC_IRI120_over_AUC_Glucose120": np.nan,
        "AUC_IRI120_over_AUC_Glucose120_x_Matsuda_index": np.nan,
    }

    # Require all five time points for these standard OGTT indices.
    if np.any(np.isnan(g)) or np.any(np.isnan(i)):
        return out

    g0, g30 = g[0], g[1]
    i0, i30 = i[0], i[1]
    mean_g = np.mean(g)
    mean_i = np.mean(i)

    if g0 > 0 and i0 > 0 and mean_g > 0 and mean_i > 0:
        out["Matsuda_index"] = 10000.0 / np.sqrt(g0 * i0 * mean_g * mean_i)

    if (g30 - g0) != 0:
        out["Insulinogenic_index"] = (i30 - i0) / (g30 - g0)

    if i0 > 0 and np.isfinite(out["Insulinogenic_index"]):
        out["Insulinogenic_index_x_1_over_fasting_IRI"] = out["Insulinogenic_index"] / i0

    if np.isfinite(out["Matsuda_index"]) and np.isfinite(out["Insulinogenic_index"]):
        out["Insulinogenic_index_x_Matsuda_index"] = (
            out["Insulinogenic_index"] * out["Matsuda_index"]
        )

    auc_g = np.trapezoid(g, t)
    auc_i = np.trapezoid(i, t)
    out["AUC_Glucose_0_120"] = auc_g
    out["AUC_IRI_0_120"] = auc_i

    if auc_g > 0:
        out["AUC_IRI120_over_AUC_Glucose120"] = auc_i / auc_g

    if np.isfinite(out["AUC_IRI120_over_AUC_Glucose120"]) and np.isfinite(out["Matsuda_index"]):
        out["AUC_IRI120_over_AUC_Glucose120_x_Matsuda_index"] = (
            out["AUC_IRI120_over_AUC_Glucose120"] * out["Matsuda_index"]
        )

    return out


def calculate_ogtt_indices(row):
    return calculate_ogtt_indices_from_values(
        row[G_COLS].to_numpy(dtype=float),
        row[I_COLS].to_numpy(dtype=float),
    )


def make_single_subject_dataframe(subject, g_values, i_values):
    data = {SUBJECT_COL: [subject]}
    for col, val in zip(G_COLS, g_values):
        data[col] = [val]
    for col, val in zip(I_COLS, i_values):
        data[col] = [val]
    return pd.DataFrame(data)


def load_ogtt_file(file_like, sheet_name=0):
    name = getattr(file_like, "name", str(file_like))
    suffix = Path(name).suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(file_like, sheet_name=sheet_name)
    elif suffix == ".csv":
        df = pd.read_csv(file_like)
    else:
        raise ValueError("Excel（.xlsx/.xls）またはCSVファイルを指定してください。")

    required = [SUBJECT_COL] + G_COLS + I_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "必要な列がありません: " + ", ".join(missing) +
            "\n必要列: " + ", ".join(required)
        )

    for c in G_COLS + I_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def fit_one_subject(row, var_G, var_I, subject_id, method="Nelder-Mead"):
    odeparams = {
        "a1": 5.99,
        "a2": 2.14,
        "a3": 0.0013,
        "t1": 15.60,
        "t2": 137.2,
        "t3": 258.3,
        "r20": 0.006,
        "hepasi": 1,
        "gamma_bar": 1,
        "gamma": 2.5e-6 * 17500,
    }

    init = [80.1842, 5.8462, 60.9341, 443.7764]

    LB = np.array([0.01, 0.01], dtype=float)
    UB = np.array([10.0, 3.0], dtype=float)

    g = row[G_COLS].to_numpy(dtype=float)
    i = row[I_COLS].to_numpy(dtype=float)
    t = TDATA.copy()

    mask = ~(np.isnan(g) | np.isnan(i))
    g = g[mask]
    i = i[mask]
    t = t[mask]

    if len(t) < 4:
        return {
            "subject": subject_id,
            "success": False,
            "message": "有効なOGTT時点が4点未満です",
        }

    weights_G = (1 / var_G.to_numpy(dtype=float))[mask]
    weights_I = (1 / var_I.to_numpy(dtype=float))[mask]

    costparams = {
        "init": init,
        "LB": LB,
        "UB": UB,
        "weights_G": weights_G,
        "weights_I": weights_I,
    }

    data = {"t": t, "G": g, "I": i}

    def costfun(theta):
        theta = np.asarray(theta, dtype=float)
        if np.any(theta < LB) or np.any(theta > UB):
            return 1e10 + np.sum((np.maximum(LB-theta, 0) + np.maximum(theta-UB, 0))**2) * 1e10
        S, _, _, _ = OGTT_cost_function_universal(theta[0], theta[1], data, costparams, odeparams)
        return S

    if method == "Nelder-Mead":
        res = minimize(
            costfun,
            x0=np.array([1.0, 0.8]),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-6, "maxfev": 500},
        )
    else:
        res = minimize(
            costfun,
            x0=np.array([1.0, 0.8]),
            method="L-BFGS-B",
            bounds=list(zip(LB, UB)),
            options={"ftol": 1e-6, "gtol": 1e-6, "maxfun": 500},
        )

    sigma, si = res.x
    wrss, true_error, gsim, isim = OGTT_cost_function_universal(
        sigma, si, data, costparams, odeparams
    )

    if gsim is None or isim is None:
        return {
            "subject": subject_id,
            "success": False,
            "message": "ODE simulation failed after optimization",
        }

    ss = np.nansum(g**2) + np.nansum(i**2)
    rsq = 1 - true_error / ss if ss > 0 else np.nan
    aic = 2 * 2 + len(t) * np.log(len(t) * wrss) if wrss > 0 else np.nan

    out = {
        "subject": subject_id,
        "success": bool(res.success),
        "message": str(res.message),
        "sigma": sigma,
        "si": si,
        "mDI_sigma_x_si": sigma * si,
        "costfun_WRSS": wrss,
        "true_error": true_error,
        "RSQ": rsq,
        "AIC": aic,
        "nit": getattr(res, "nit", np.nan),
        "nfev": getattr(res, "nfev", np.nan),
        "n_timepoints_used": len(t),
        "hit_sigma_lower": np.isclose(sigma, LB[0], rtol=0, atol=1e-4),
        "hit_sigma_upper": np.isclose(sigma, UB[0], rtol=0, atol=1e-4),
        "hit_si_lower": np.isclose(si, LB[1], rtol=0, atol=1e-4),
        "hit_si_upper": np.isclose(si, UB[1], rtol=0, atol=1e-4),
    }

    out.update(calculate_ogtt_indices_from_values(row[G_COLS].to_numpy(dtype=float), row[I_COLS].to_numpy(dtype=float)))

    for tt, val in zip(TDATA.astype(int), gsim):
        out[f"Gsim_{tt}"] = val
    for tt, val in zip(TDATA.astype(int), isim):
        out[f"Isim_{tt}"] = val

    return out


def fit_all(df, max_patients=None, method="Nelder-Mead", progress_callback=None):
    if max_patients is not None:
        df_run = df.head(int(max_patients)).copy()
    else:
        df_run = df.copy()

    var_G = df[G_COLS].std(skipna=True)
    var_I = df[I_COLS].std(skipna=True)

    results = []
    total = len(df_run)
    for n, (_, row) in enumerate(df_run.iterrows(), start=1):
        subject_id = row[SUBJECT_COL]
        if progress_callback is not None:
            progress_callback(n, total, subject_id)
        try:
            results.append(fit_one_subject(row, var_G, var_I, subject_id, method=method))
        except Exception as e:
            results.append({
                "subject": subject_id,
                "success": False,
                "message": f"error: {repr(e)}",
            })

    return pd.DataFrame(results)


def make_template_dataframe():
    return pd.DataFrame({
        "subject": ["case001", "case002"],
        "G0": [90, 95],
        "G30": [150, 160],
        "G60": [140, 150],
        "G90": [120, 130],
        "G120": [110, 115],
        "I0": [5, 6],
        "I30": [45, 50],
        "I60": [40, 42],
        "I90": [25, 30],
        "I120": [15, 18],
    })
