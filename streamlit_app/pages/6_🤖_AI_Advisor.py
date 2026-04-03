import streamlit as st
import requests
import pandas as pd

API_BASE = "http://localhost:8000/api/v1"

st.set_page_config(page_title="AI Advisor", page_icon="🤖", layout="wide")
st.title("🤖 AI Loan Advisor")

# Session state for chat history
if "advisor_history" not in st.session_state:
    st.session_state["advisor_history"] = []


# --- Two-column layout for form and results ---
col1, col2 = st.columns([1, 2])

with col1:
    st.header("Borrower Details")
    borrower_data = {}
    borrower_data["Age"] = st.number_input("Age", min_value=18, max_value=100, value=35)
    borrower_data["Gender"] = st.selectbox("Gender", ["Male", "Female", "Other"])
    borrower_data["Employment_Type"] = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Business", "Unemployed"])
    borrower_data["Monthly_Income"] = st.number_input("Monthly Income", min_value=0, value=50000)
    borrower_data["Num_Dependents"] = st.number_input("Number of Dependents", min_value=0, max_value=10, value=1)
    borrower_data["Loan_Amount"] = st.number_input("Loan Amount", min_value=0, value=100000)
    borrower_data["Loan_Tenure"] = st.number_input("Loan Tenure (months)", min_value=1, value=36)
    borrower_data["Interest_Rate"] = st.number_input("Interest Rate (%)", min_value=0.0, max_value=50.0, value=12.5)
    borrower_data["Loan_Type"] = st.selectbox("Loan Type", ["Home", "Auto", "Personal", "Business", "Education"])
    borrower_data["Collateral_Value"] = st.number_input("Collateral Value", min_value=0, value=120000)
    borrower_data["Outstanding_Loan_Amount"] = st.number_input("Outstanding Loan Amount", min_value=0, value=100000)
    borrower_data["Monthly_EMI"] = st.number_input("Monthly EMI", min_value=0, value=5000)
    borrower_data["Payment_History"] = st.selectbox("Payment History", ["On-Time", "Delayed", "Missed"])
    borrower_data["Num_Missed_Payments"] = st.number_input("Num Missed Payments", min_value=0, value=0)
    borrower_data["Days_Past_Due"] = st.number_input("Days Past Due", min_value=0, value=0)
    borrower_data["Collection_Attempts"] = st.number_input("Collection Attempts", min_value=0, value=0)
    borrower_data["Collection_Method"] = st.selectbox("Collection Method", ["Calls", "Emails", "Settlement Offer", "Legal Notice", "Debt Collectors"])
    borrower_data["Legal_Action_Taken"] = st.selectbox("Legal Action Taken", ["No", "Yes"])
    analyse = st.button("Analyse Borrower")

with col2:
    st.header("Results & AI Insights")
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "narrative" not in st.session_state:
        st.session_state["narrative"] = ""

    if analyse:
        with st.spinner("Predicting outcome..."):
            # Fields aligned with PredictionRequest schema v1
            pred_resp = requests.post(f"{API_BASE}/predict", json=borrower_data)
            if pred_resp.status_code == 200:
                pred_result = pred_resp.json()
                st.session_state["prediction_result"] = pred_result
                explain_payload = {
                    "borrower_data": borrower_data,
                    "prediction_result": pred_result
                }
                # Fields aligned with PredictionRequest schema v1
                explain_resp = requests.post(f"{API_BASE}/advisor/explain", json=explain_payload)
                if explain_resp.status_code == 200:
                    st.session_state["narrative"] = explain_resp.json()["narrative"]
                else:
                    st.session_state["narrative"] = "AI explanation unavailable."
            else:
                st.session_state["prediction_result"] = None
                st.session_state["narrative"] = "Prediction failed."

    if st.session_state["prediction_result"]:
        pred_map = {0: "Written Off", 1: "Partially Recovered", 2: "Fully Recovered"}
        pred = st.session_state["prediction_result"].get("prediction")
        conf = st.session_state["prediction_result"].get("probability", 0)
        st.markdown(f"### Prediction: <span style='color:#1f77b4;font-weight:bold'>{pred_map.get(pred, pred)}</span> ", unsafe_allow_html=True)
        st.metric("Confidence", f"{conf:.1%}")
        st.info(st.session_state["narrative"])

        # --- 2x2 Chart Grid ---
        import plotly.graph_objects as go
        import plotly.express as px
        import numpy as np
        chart_cols = st.columns(2)
        chart_cols2 = st.columns(2)
        # Chart 1: Risk Gauge
        gauge_color = {0: "#ff6b6b", 1: "#ffa500", 2: "#51cf66"}.get(pred, "#888")
        with chart_cols[0]:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=conf*100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0
                },
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Risk Gauge"}
            ))
            fig_gauge.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_gauge, use_container_width=True)
        # Chart 2: Recovery Probability Donut
        class_probs = st.session_state["prediction_result"].get("class_probabilities", [0, 0, 0])
        with chart_cols[1]:
            fig_pie = px.pie(
                names=["Fully Recovered", "Partially Recovered", "Written Off"],
                values=[class_probs[2], class_probs[1], class_probs[0]],
                hole=0.5,
                color_discrete_sequence=["#51cf66", "#ffa500", "#ff6b6b"]
            )
            fig_pie.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), showlegend=True, plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_pie, use_container_width=True)
        # Chart 3: SHAP Feature Importance Bar
        shap_feats = st.session_state["prediction_result"].get("shap_top_features")
        if shap_feats:
            shap_names = [f for f, v in shap_feats]
            shap_vals = [v for f, v in shap_feats]
        else:
            shap_names = []
            shap_vals = []
        with chart_cols2[0]:
            if shap_names:
                fig_bar = px.bar(
                    x=shap_vals,
                    y=shap_names,
                    orientation="h",
                    color=shap_vals,
                    color_continuous_scale=["#ff6b6b", "#1f77b4"],
                    labels={"x": "Importance", "y": "Feature"},
                    title="SHAP Feature Importance"
                )
                fig_bar.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_bar, use_container_width=True)
        # Chart 4: Borrower Risk Radar
        with chart_cols2[1]:
            radar_axes = [
                min(borrower_data["Monthly_EMI"] / borrower_data["Monthly_Income"], 1) if borrower_data["Monthly_Income"] > 0 else 1,  # DTI Risk
                min(borrower_data["Days_Past_Due"] / 180, 1),  # Overdue Risk
                min(borrower_data["Num_Missed_Payments"] / 10, 1),  # Payment Risk
                min(borrower_data["Outstanding_Loan_Amount"] / borrower_data["Collateral_Value"], 1) if borrower_data["Collateral_Value"] > 0 else 1,  # Collateral Risk
                1 - min(borrower_data["Monthly_Income"] / 200000, 1)  # Income Risk
            ]
            radar_labels = ["DTI Risk", "Overdue Risk", "Payment Risk", "Collateral Risk", "Income Risk"]
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=radar_axes + [radar_axes[0]],
                theta=radar_labels + [radar_labels[0]],
                fill='toself',
                name='Risk',
                line_color='red',
                fillcolor='rgba(255,107,107,0.3)'
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=False,
                height=250,
                margin=dict(l=10, r=10, t=40, b=10),
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # --- Restructuring UI ---
        if pred == 0:
            if "restructure_proposal" not in st.session_state or st.session_state.get("_last_restructure_pred") != conf:
                # Auto-call restructure API only if not already done for this prediction
                restructure_payload = {"borrower_data": borrower_data, "prediction_result": st.session_state["prediction_result"]}
                try:
                    restructure_resp = requests.post(f"{API_BASE}/advisor/restructure", json=restructure_payload, timeout=30)
                    if restructure_resp.status_code == 200:
                        st.session_state["restructure_proposal"] = restructure_resp.json()
                        st.session_state["_last_restructure_pred"] = conf
                    else:
                        st.session_state["restructure_proposal"] = None
                except Exception as e:
                    st.session_state["restructure_proposal"] = None
            proposal = st.session_state.get("restructure_proposal")
            if proposal:
                st.warning("⚠️ High Risk — Restructuring Recommended")
                st.info(proposal.get("risk_summary", "No risk summary."))
                pathway = proposal.get("proposed_pathway", {})
                cols = st.columns(3)
                for i, actor in enumerate(["actor_1", "actor_2", "actor_3"]):
                    with cols[i]:
                        card = pathway.get(actor, {})
                        with st.container(border=True):
                            st.markdown(f"**Role:** {card.get('role','')}")
                            st.markdown(f"**Name:** {card.get('name','')}")
                            st.markdown(f"**Action:** {card.get('action','')}")
                with st.expander("Repayment Structure & Rationale"):
                    st.markdown(f"**Repayment Structure:** {proposal.get('repayment_structure','')}")
                    st.markdown(f"**Risk Reduction:** {proposal.get('risk_reduction','')}")
                    st.markdown(f"**Rationale:** {proposal.get('rationale','')}")
                # Approval buttons
                dec_cols = st.columns(2)
                if dec_cols[0].button("✅ Approve Pathway"):
                    st.session_state["restructure_decision"] = "approved"
                    st.success("Pathway approved and sent for implementation.")
                if dec_cols[1].button("❌ Reject & Escalate"):
                    st.session_state["restructure_decision"] = "rejected"
                    st.error("Pathway rejected and escalated to senior officer.")

# --- Chat input and history at top level (not inside columns) ---
st.subheader("AI Advisor Chat")
for msg in st.session_state["advisor_history"]:
    if msg["role"] == "user":
        st.chat_message("user").write(msg["content"])
    else:
        st.chat_message("assistant").write(msg["content"])

user_input = st.chat_input("Ask the AI Advisor...")
if user_input and st.session_state["prediction_result"]:
    # Fields aligned with PredictionRequest schema v1
    chat_payload = {
        "message": user_input,
        "borrower_data": borrower_data,
        "prediction_result": st.session_state["prediction_result"],
        "history": st.session_state["advisor_history"]
    }
    chat_resp = requests.post(f"{API_BASE}/advisor/chat", json=chat_payload)
    if chat_resp.status_code == 200:
        reply = chat_resp.json()["reply"]
        st.session_state["advisor_history"].append({"role": "user", "content": user_input})
        st.session_state["advisor_history"].append({"role": "assistant", "content": reply})
        st.chat_message("user").write(user_input)
        st.chat_message("assistant").write(reply)
    else:
        st.warning("AI chat unavailable.")
if st.button("Clear conversation"):
    st.session_state["advisor_history"] = []
