import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from iss_core import (
    TDATA,
    SUBJECT_COL,
    G_COLS,
    I_COLS,
    load_ogtt_file,
    fit_all,
    fit_one_subject,
    make_template_dataframe,
    make_single_subject_dataframe,
)

APP_TITLE = "ISS model-based OGTT Calculator"
APP_VERSION = "1.1"
GROUP_NAME = "神戸大学臨床糖尿病グループ"

st.set_page_config(page_title=f"{APP_TITLE} v{APP_VERSION}", layout="wide")

st.title(APP_TITLE)
st.markdown(f"### {GROUP_NAME}")
st.caption(f"Version {APP_VERSION}")

st.markdown(
    """
このアプリは、OGTTの血糖値・インスリン値から ISS model-based fitting を行い、
`sigma`、`si`、および `mDI = sigma × si` を推定する研究用 calculator です。

あわせて、以下のOGTT由来指標を自動計算します。

- Matsuda index
- Insulinogenic index
- Insulinogenic index × Matsuda index
- Insulinogenic index × 1 / fasting IRI
- AUC_IRI 0–120 / AUC_glucose 0–120 × Matsuda index

**入力単位**: Glucose = mg/dL, Insulin/IRI = μU/mL  
**入力時点**: 0, 30, 60, 90, 120 min
"""
)

with st.expander("入力テンプレートをダウンロード"):
    template_df = make_template_dataframe()
    st.dataframe(template_df, use_container_width=True)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        template_df.to_excel(writer, index=False, sheet_name="template")
    st.download_button(
        "Excelテンプレートをダウンロード",
        data=buf.getvalue(),
        file_name="ISS_OGTT_input_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with st.sidebar:
    st.header("解析設定")
    method = st.selectbox("最適化法", ["Nelder-Mead", "L-BFGS-B"], index=0)
    mode = st.radio("解析モード", ["1例ずつ入力", "Excel/CSVで一括解析"], index=0)
    st.markdown("---")
    st.caption("初回は1例または10例程度で動作確認することを推奨します。")


def show_results_and_graphs(df, results_df):
    st.subheader("解析結果")
    preferred_cols = [
        "subject", "success", "sigma", "si", "mDI_sigma_x_si",
        "Matsuda_index", "Insulinogenic_index",
        "Insulinogenic_index_x_Matsuda_index",
        "Insulinogenic_index_x_1_over_fasting_IRI",
        "AUC_IRI120_over_AUC_Glucose120_x_Matsuda_index",
        "RSQ", "AIC", "message",
    ]
    show_cols = [c for c in preferred_cols if c in results_df.columns]
    other_cols = [c for c in results_df.columns if c not in show_cols]
    st.dataframe(results_df[show_cols + other_cols], use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("解析症例数", len(results_df))
    c2.metric("成功例", int(results_df["success"].sum()) if "success" in results_df else 0)
    c3.metric("失敗例", int((~results_df["success"]).sum()) if "success" in results_df else 0)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        results_df.to_excel(writer, index=False, sheet_name="results")
    st.download_button(
        "結果Excelをダウンロード",
        data=output.getvalue(),
        file_name="ISS_OGTT_fit_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Fitting確認グラフ")
    subjects = results_df["subject"].tolist()
    selected_subject = st.selectbox("表示する症例", subjects)

    row = df[df[SUBJECT_COL] == selected_subject].iloc[0]
    resrow = results_df[results_df["subject"] == selected_subject].iloc[0]

    if not bool(resrow.get("success", False)):
        st.warning("この症例は fitting に失敗しているため、グラフを表示できません。")
        return

    g_obs = row[G_COLS].to_numpy(dtype=float)
    i_obs = row[I_COLS].to_numpy(dtype=float)
    g_sim = resrow[[f"Gsim_{int(t)}" for t in TDATA]].to_numpy(dtype=float)
    i_sim = resrow[[f"Isim_{int(t)}" for t in TDATA]].to_numpy(dtype=float)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(TDATA, g_obs, "o-", label="Observed glucose")
        ax.plot(TDATA, g_sim, "s--", label="Simulated glucose")
        ax.set_xlabel("Time during OGTT (min)")
        ax.set_ylabel("Glucose (mg/dL)")
        ax.set_title(f"Subject {selected_subject}: glucose fit")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(TDATA, i_obs, "o-", label="Observed insulin")
        ax.plot(TDATA, i_sim, "s--", label="Simulated insulin")
        ax.set_xlabel("Time during OGTT (min)")
        ax.set_ylabel("Insulin / IRI (μU/mL)")
        ax.set_title(f"Subject {selected_subject}: insulin fit")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)


if mode == "1例ずつ入力":
    st.header("1例ずつ入力")
    subject = st.text_input("Subject ID", value="case001")

    col_g, col_i = st.columns(2)
    with col_g:
        st.subheader("Glucose, mg/dL")
        g0 = st.number_input("G0", value=90.0, step=1.0)
        g30 = st.number_input("G30", value=150.0, step=1.0)
        g60 = st.number_input("G60", value=140.0, step=1.0)
        g90 = st.number_input("G90", value=120.0, step=1.0)
        g120 = st.number_input("G120", value=110.0, step=1.0)
    with col_i:
        st.subheader("Insulin / IRI, μU/mL")
        i0 = st.number_input("I0", value=5.0, step=0.5)
        i30 = st.number_input("I30", value=45.0, step=0.5)
        i60 = st.number_input("I60", value=40.0, step=0.5)
        i90 = st.number_input("I90", value=25.0, step=0.5)
        i120 = st.number_input("I120", value=15.0, step=0.5)

    if st.button("この1例を計算", type="primary"):
        df_single = make_single_subject_dataframe(
            subject,
            [g0, g30, g60, g90, g120],
            [i0, i30, i60, i90, i120],
        )
        var_G = pd.Series([1.0] * len(G_COLS), index=G_COLS)
        var_I = pd.Series([1.0] * len(I_COLS), index=I_COLS)
        with st.spinner("Fitting中です。"):
            result = fit_one_subject(
                df_single.iloc[0],
                var_G=var_G,
                var_I=var_I,
                subject_id=subject,
                method=method,
            )
        results_df = pd.DataFrame([result])
        st.session_state["df"] = df_single
        st.session_state["results_df"] = results_df
        st.success("解析が完了しました。")

elif mode == "Excel/CSVで一括解析":
    uploaded_file = st.file_uploader(
        "OGTTデータのExcelまたはCSVをアップロードしてください",
        type=["xlsx", "xls", "csv"],
    )

    run_all = st.checkbox("全例を解析する", value=False)
    max_patients = st.number_input(
        "解析する最大症例数",
        min_value=1,
        max_value=10000,
        value=10,
        step=1,
        disabled=run_all,
    )

    if uploaded_file is not None:
        try:
            df = load_ogtt_file(uploaded_file)
            st.success("ファイルを読み込みました。")
            st.subheader("入力データ preview")
            st.dataframe(df.head(), use_container_width=True)

            if st.button("Fittingを実行", type="primary"):
                progress_bar = st.progress(0)
                status = st.empty()

                def progress_callback(n, total, subject_id):
                    progress_bar.progress(n / total)
                    status.write(f"[{n}/{total}] fitting subject = {subject_id}")

                with st.spinner("Fitting中です。症例数が多い場合は時間がかかります。"):
                    results_df = fit_all(
                        df,
                        max_patients=None if run_all else int(max_patients),
                        method=method,
                        progress_callback=progress_callback,
                    )

                st.session_state["df"] = df
                st.session_state["results_df"] = results_df
                st.success("解析が完了しました。")

        except Exception as e:
            st.error(str(e))

if "results_df" in st.session_state:
    show_results_and_graphs(st.session_state["df"], st.session_state["results_df"])

st.markdown("---")
st.caption(
    "For research use only. This calculator is not intended for clinical diagnosis or treatment decision-making."
)
