import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Load predictions ----------
@st.cache_data
def load_data():
    df = pd.read_csv('model_direct_predictions.csv')
    # Rename columns for clarity
    df.columns = ['team', 'P_Group_or_R16', 'P_QF', 'P_SF', 'P_Final', 'P_Win', 'P_QF_or_better']
    # Add derived columns
    df['P_Beyond_Group'] = 1 - df['P_Group_or_R16']   # reaches at least Round of 32
    df['P_Beyond_R32'] = df['P_QF'] + df['P_SF'] + df['P_Final'] + df['P_Win']   # reaches at least Round of 16 (since QF is beyond R16)
    # Note: P_Beyond_R16 is same as P_QF_or_better, but we'll keep both
    df['P_Beyond_R16'] = df['P_QF_or_better']
    df['P_Beyond_QF'] = df['P_SF'] + df['P_Final'] + df['P_Win']
    df['P_Beyond_SF'] = df['P_Final'] + df['P_Win']
    df['P_Final_or_Win'] = df['P_Final'] + df['P_Win']
    return df

df = load_data()

# ---------- Sidebar ----------
st.set_page_config(page_title="World Cup 2026 Predictor", layout="wide")
st.title("🏆 FIFA World Cup 2026 – Team Progression Probabilities")
st.markdown("Based on historical data (2002-2022) using ordinal logistic regression.")

# Team selection
team_list = sorted(df['team'].tolist())
selected_team = st.selectbox("Select a team", team_list)

# ---------- Main panel ----------
if selected_team:
    row = df[df['team'] == selected_team].iloc[0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Stage Probabilities")
        prob_data = {
            "Stage": ["Group / R32 / R16 exit", "Quarter‑finalist", "Semi‑finalist", "Finalist", "Champion"],
            "Probability": [row['P_Group_or_R16'], row['P_QF'], row['P_SF'], row['P_Final'], row['P_Win']]
        }
        prob_df = pd.DataFrame(prob_data)
        st.dataframe(prob_df, use_container_width=True)
        
        # Bar chart
        fig, ax = plt.subplots()
        ax.barh(prob_df["Stage"], prob_df["Probability"], color='skyblue')
        ax.set_xlabel("Probability")
        ax.set_title(f"{selected_team} – Outcome Probabilities")
        st.pyplot(fig)
    
    with col2:
        st.subheader("🎯 Cumulative Advancement Probabilities")
        cum_data = {
            "Stage": [
                "Qualify beyond Group stage (→ R32 or further)",
                "Qualify beyond Round of 32 (→ R16 or further)",
                "Qualify beyond Round of 16 (→ QF or further)",
                "Qualify beyond Quarter‑finals (→ SF or further)",
                "Qualify beyond Semi‑finals (→ Final or win)"
            ],
            "Probability": [
                row['P_Beyond_Group'],
                row['P_Beyond_R32'],
                row['P_Beyond_R16'],
                row['P_Beyond_QF'],
                row['P_Beyond_SF']
            ]
        }
        cum_df = pd.DataFrame(cum_data)
        st.dataframe(cum_df, use_container_width=True)
        
        fig2, ax2 = plt.subplots()
        ax2.barh(cum_df["Stage"], cum_df["Probability"], color='lightgreen')
        ax2.set_xlabel("Probability")
        st.pyplot(fig2)

# ---------- Full table (expandable) ----------
st.markdown("---")
with st.expander("📋 Show full predictions for all teams"):
    display_df = df.copy()
    display_df = display_df.round(3)
    display_df = display_df[['team', 'P_QF_or_better', 'P_Win', 'P_Final', 'P_SF', 'P_QF']]
    display_df.columns = ['Team', 'P(QF or better)', 'P(Win)', 'P(Final)', 'P(SF)', 'P(QF)']
    display_df = display_df.sort_values('P(QF or better)', ascending=False)
    st.dataframe(display_df, use_container_width=True)

st.caption("Predictions are from an ordinal logistic regression model trained on World Cup data 2002-2022. 'Group / R32 / R16 exit' includes all teams that did not reach the quarter‑finals. Early knockout rounds (R32, R16) are not separately modelled due to data limitations.")