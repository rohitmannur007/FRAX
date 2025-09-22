import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
import pandas as pd
import torch
import numpy as np
from dotenv import load_dotenv
import altair as alt
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score
from src.graph_builder import build_transaction_graph
from src.gnn_model import GCNClassifier
from src.data_prep import basic_cleaning, feature_engineering
from src.llm_agent import LLMAgent

# Set page config for professional dashboard
st.set_page_config(
    page_title="FRAX - Advanced Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://example.com/help',
        'Report a bug': 'https://example.com/bug',
        'About': "# FRAX: AI-Powered Fraud Detection"
    }
)

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# LLM class setup with error handling
if OPENAI_API_KEY:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    class LLMAgentOpenAI:
        def __init__(self, model_name="gpt-4o-mini"):
            self.model = model_name
        def explain_edge(self, row_dict, model_pred_prob=None):
            prompt = "You are an expert fraud investigator. Analyze the transaction:\n"
            for k, v in row_dict.items():
                prompt += f"- {k}: {v}\n"
            if model_pred_prob is not None:
                prompt += f"- Model Probability: {model_pred_prob:.2f}\n"
            prompt += "\nProvide a detailed explanation of potential fraud indicators, risk level, and suggest 2-3 specific follow-up actions."
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role":"user","content":prompt}],
                    max_tokens=300,
                    temperature=0.7
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                return f"Error generating explanation: {str(e)}"
    llm = LLMAgentOpenAI()
else:
    llm = LLMAgent()
    st.warning("OpenAI API key not found. LLM explanations may be limited.")

# Load GNN model with caching and error handling
@st.cache_resource(show_spinner=False)
def load_gnn_model(model_path='models/gnn_model.pt'):
    in_channels = 2
    model = GCNClassifier(in_channels=in_channels)
    try:
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        return model
    except FileNotFoundError:
        return None

gnn_model = load_gnn_model()
if gnn_model is None:
    st.error("GNN model not found at 'models/gnn_model.pt'. Please train the model using src/train_gnn.py.")
    st.stop()

# Professional CSS styling with more specific selectors for better visibility in dark mode
st.markdown("""
    <style>
    .main { background-color: #f0f4f8; }
    .stApp { max-width: 1400px; margin: 0 auto; }
    .block-container { padding: 1rem; }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    div.stMetric {
        background-color: white !important;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        min-width: 150px;
        height: 120px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    div.stMetric [data-testid="stMetricLabel"] {
        color: #333333 !important;
    }
    div.stMetric [data-testid="stMetricLabel"] div:first-child {
        color: #333333 !important;
        font-weight: bold !important;
        font-size: 1rem !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        line-height: 1.2 !important;
    }
    div.stMetric [data-testid="stMetricLabel"] svg {
        fill: #666666 !important;  /* Darker color for help icon */
    }
    div.stMetric [data-testid="stMetricValue"] {
        color: #000000 !important;
        font-size: 1.5rem !important;
        margin-top: 5px !important;
    }
    div.stMetric [data-testid="stMetricDelta"] {
        color: #4CAF50 !important;
        font-size: 1rem !important;
    }
    .stDataFrame {
        border: 1px solid #ddd;
        border-radius: 4px;
        overflow: hidden;
    }
    /* Force light theme for metrics in dark mode */
    [data-testid="stAppViewContainer"] div.stMetric {
        background-color: #ffffff !important;
    }
    [data-testid="stAppViewContainer"] div.stMetric * {
        color: #000000 !important;
    }
    [data-testid="stAppViewContainer"] div.stMetric [data-testid="stMetricLabel"] * {
        color: #333333 !important;
    }
    [data-testid="stAppViewContainer"] div.stMetric [data-testid="stMetricDelta"] * {
        color: #4CAF50 !important;
    }
    /* Responsive */
    @media (max-width: 1200px) {
        div.stMetric [data-testid="stMetricLabel"] div:first-child {
            font-size: 0.85rem !important;
        }
        div.stMetric [data-testid="stMetricValue"] {
            font-size: 1.2rem !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar for controls and filters
with st.sidebar:
    st.header("Dashboard Controls")
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"], help="Supported format: CSV with columns like amount, nameOrig, etc.")
    
    if uploaded_file:
        # Advanced filters
        st.subheader("Filters")
        amount_min, amount_max = st.slider("Amount Range ($)", 0.0, 1000000.0, (0.0, 50000.0), step=100.0)
        risk_min, risk_max = st.slider("Risk Score Range", 0.0, 1.0, (0.0, 1.0), step=0.01)
        action_filter = st.multiselect("Action Recommendations", ['Approve', 'Review', 'Block'], default=['Approve', 'Review', 'Block'])
        prediction_filter = st.multiselect("Prediction Type", ['Normal', 'Fraud'], default=['Normal', 'Fraud'])
        
        st.subheader("Explanation")
        idx = st.number_input("Select Transaction Index", min_value=0, max_value=9999, value=0, help="Index from the filtered table below.")

# Main dashboard content
st.title("FRAX - AI-Powered Fraud Detection Dashboard")
st.markdown("Real-time fraud analysis using Graph Neural Networks and LLM insights. Secure, efficient, and insightful.")

if uploaded_file:
    with st.spinner("Analyzing transactions... This may take a moment."):
        df = pd.read_csv(uploaded_file)
        df = basic_cleaning(df)
        df, le = feature_engineering(df)
        
        data, node_map = build_transaction_graph(df)
        with torch.no_grad():
            logits = gnn_model(data)
            probs = torch.sigmoid(logits).numpy()
            probs = np.nan_to_num(probs, nan=0.0)
        df['risk_score'] = probs
        
        # Dynamic threshold with metrics
        labels = df['isFraud'].values if 'isFraud' in df.columns else np.zeros(len(df))
        precisions, recalls, thresholds = precision_recall_curve(labels, probs)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx] if len(thresholds) > 0 else 0.5
        
        df['prediction'] = (df['risk_score'] >= best_threshold).astype(int)
        df['prediction_label'] = df['prediction'].map({0: 'Normal', 1: 'Fraud'})
        df['action'] = pd.cut(df['risk_score'], bins=[0, 0.1, 0.5, 1], labels=['Approve', 'Review', 'Block'])

    # Apply filters
    filtered_df = df[
        (df['amount'] >= amount_min) & (df['amount'] <= amount_max) &
        (df['risk_score'] >= risk_min) & (df['risk_score'] <= risk_max) &
        (df['action'].isin(action_filter)) &
        (df['prediction_label'].isin(prediction_filter))
    ]

    # Key Metrics with shorter labels for better visibility
    st.header("Key Performance Metrics")
    metrics_container = st.container()
    with metrics_container:
        cols = st.columns(5, gap="small")
        cols[0].metric("Total Txns", len(df), help="Overall count of processed transactions.")
        cols[1].metric("Frauds Detected", int(df['prediction'].sum()), delta=f"{(df['prediction'].mean()*100):.1f}%", help="Count and percentage of fraudulent transactions.")
        cols[2].metric("Avg Risk Score", f"{df['risk_score'].mean():.2f}", help="Mean fraud probability across all transactions.")
        cols[3].metric("Precision", f"{precision_score(labels, df['prediction']):.2f}", help="Accuracy of fraud predictions.")
        cols[4].metric("Recall", f"{recall_score(labels, df['prediction']):.2f}", help="Coverage of actual frauds detected.")

    # Visualizations in tabs for better navigation
    tab1, tab2, tab3 = st.tabs(["Fraud Overview", "Risk Distributions", "Amount Analysis"])

    with tab1:
        col_bar, col_pie = st.columns(2)
        with col_bar:
            st.subheader("Transaction Type Distribution")
            counts = filtered_df['prediction_label'].value_counts().reindex(['Normal', 'Fraud'], fill_value=0).reset_index()
            counts.columns = ['Type', 'Count']
            counts['Percentage'] = (counts['Count'] / counts['Count'].sum() * 100).round(1)
            bar_chart = alt.Chart(counts).mark_bar().encode(
                x='Type',
                y='Count',
                color=alt.Color('Type', scale=alt.Scale(domain=['Normal', 'Fraud'], range=['#4CAF50', '#F44336'])),
                tooltip=['Type', 'Count', 'Percentage']
            ).properties(width=350, height=300).interactive()
            st.altair_chart(bar_chart, use_container_width=True)
        
        with col_pie:
            st.subheader("Fraud Proportion")
            pie_chart = alt.Chart(counts).mark_arc(innerRadius=60).encode(
                theta='Count',
                color='Type',
                tooltip=['Type', 'Count', 'Percentage']
            ).properties(width=350, height=300)
            st.altair_chart(pie_chart, use_container_width=True)

    with tab2:
        st.subheader("Risk Score Histogram")
        risk_hist = alt.Chart(filtered_df).mark_bar().encode(
            x=alt.X('risk_score:Q', bin=alt.Bin(maxbins=30)),
            y='count()',
            color='prediction_label',
            tooltip=['risk_score', 'count()', 'prediction_label']
        ).properties(width=700, height=400).interactive()
        st.altair_chart(risk_hist, use_container_width=True)

    with tab3:
        st.subheader("Transaction Amounts Box Plot (Log Scale)")
        box_plot = alt.Chart(filtered_df).mark_boxplot().encode(
            x='prediction_label',
            y=alt.Y('amount:Q', scale=alt.Scale(type='log')),
            color='prediction_label',
            tooltip=['prediction_label', 'amount']
        ).properties(width=700, height=400).interactive()
        st.altair_chart(box_plot, use_container_width=True)

    # Interactive Data Table with sorting and highlighting
    st.header("Filtered Transactions")
    st.dataframe(
        filtered_df.style
        .background_gradient(subset=['risk_score'], cmap='RdYlGn_r', low=0, high=1)
        .format({'amount': '${:,.2f}', 'risk_score': '{:.2f}'})
        .set_properties(**{'text-align': 'center'}),
        use_container_width=True,
        height=400
    )

    # AI Explanation Section
    st.header("AI-Powered Transaction Insights")
    if st.button("Generate Explanation", type="primary"):
        if 0 <= idx < len(filtered_df):
            row = filtered_df.iloc[idx]
            prob = row['risk_score']
            row_dict = row.to_dict()
            with st.spinner("Generating AI analysis..."):
                explanation = llm.explain_edge(row_dict, model_pred_prob=prob)
            st.subheader("Selected Transaction Details")
            st.json(row_dict)
            st.subheader("Risk Assessment")
            st.markdown(f"**Score:** {prob:.2f} | **Action:** {row['action']} | **Prediction:** {row['prediction_label']}")
            st.subheader("Expert Analysis")
            st.markdown(explanation)
        else:
            st.error("Invalid index. Please select a valid row from the table.")

    # Report Generation
    st.header("Export Report")
    report_type = st.selectbox("Report Format", ["JSON Summary", "Full CSV", "PDF (Coming Soon)"])
    if st.button("Generate Report"):
        if report_type == "JSON Summary":
            report = {
                'Total Transactions': len(filtered_df),
                'Frauds Detected': int(filtered_df['prediction'].sum()),
                'Average Risk Score': float(filtered_df['risk_score'].mean()),
                'Most Suspicious Accounts': filtered_df[filtered_df['prediction'] == 1]['nameOrig'].value_counts().head(10).to_dict(),
                'Performance Metrics': {
                    'Precision': float(precision_score(labels, df['prediction'])),
                    'Recall': float(recall_score(labels, df['prediction'])),
                    'F1 Score': float(f1_score(labels, df['prediction']))
                }
            }
            st.json(report)
        elif report_type == "Full CSV":
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name='frax_filtered_report.csv',
                mime='text/csv',
                type="primary"
            )
        else:
            st.info("PDF export is under development.")

else:
    st.info("Upload a CSV file via the sidebar to start fraud detection analysis.")
    st.markdown("### Sample Data Format")
    sample_df = pd.DataFrame({
        'step': [1, 2],
        'type': ['PAYMENT', 'TRANSFER'],
        'amount': [9839.64, 181.00],
        'nameOrig': ['C1231006815', 'C1666544295'],
        'oldbalanceOrg': [170136.0, 223.0],
        'newbalanceOrig': [160296.36, 42.0]
    })
    st.dataframe(sample_df)