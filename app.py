"""Run: streamlit run app.py"""
import pandas as pd
import streamlit as st
from data import NAMES, load, charts
from evaluate import MODELS, evaluate, best_model
from recommend import forecast_next, recommend

st.title("Medico: medicine demand forecast")
m = load()
best = best_model(m)
tab1, tab2, tab3 = st.tabs(["Reorder", "Model comparison", "Data"])
with tab1:
    model = st.selectbox("Model", list(MODELS), index=list(MODELS).index(best))
    minimum = st.number_input("Minimum stock level", 0, value=1000)
    stock = st.data_editor(pd.DataFrame({"Group": list(NAMES.values()), "Current stock": [int(m[c].iloc[-1]) for c in NAMES]}),
                           disabled=["Group"], hide_index=True)
    rows = []
    for c, have in zip(NAMES, stock["Current stock"].fillna(0)):
        p = forecast_next(m, c, model)
        rows.append([NAMES[c], round(p), *recommend(have, p, minimum)])
    st.table(pd.DataFrame(rows, columns=["Group", "Predicted next month", "Status", "Order"]))
with tab2:
    r = evaluate(m)
    st.dataframe(r.groupby("model")[["MAE", "RMSE", "Accuracy_%"]].mean().round(1))
    st.dataframe(r.round(1), hide_index=True)
with tab3:
    for f in charts(m):
        st.pyplot(f)
