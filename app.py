"""
Online Payment Fraud Detection - Streamlit Application

A modern, user-friendly interface for detecting fraudulent transactions.
Uses ML model trained with one-hot encoded features.
"""

import streamlit as st
import numpy as np
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils import (
    engineer_features, 
    load_model, 
    predict_fraud, 
    get_risk_factors,
    format_currency,
    get_transaction_types,
    HIGH_RISK_TYPES
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS STYLING
# ============================================================================

st.markdown("""
<style>
    /* Main container */
    .main > div {
        padding-top: 1rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 15px 50px rgba(0,0,0,0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.8rem;
        margin: 0;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.2rem;
        margin-top: 0.75rem;
    }
    
    /* Model info card */
    .model-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 1rem;
    }
    
    .model-card h4 {
        color: #00d9ff;
        margin: 0 0 1rem 0;
    }
    
    /* Metric styling */
    .metric-row {
        display: flex;
        justify-content: space-between;
        padding: 0.5rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    
    .metric-label {
        color: rgba(255,255,255,0.7);
    }
    
    .metric-value {
        color: #00ff88;
        font-weight: 600;
    }
    
    /* Result cards */
    .result-fraud {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 40px rgba(255,65,108,0.4);
        animation: pulseRed 2s infinite;
    }
    
    .result-legitimate {
        background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 40px rgba(0,176,155,0.3);
    }
    
    @keyframes pulseRed {
        0% { box-shadow: 0 0 0 0 rgba(255, 65, 108, 0.5); }
        70% { box-shadow: 0 0 0 25px rgba(255, 65, 108, 0); }
        100% { box-shadow: 0 0 0 0 rgba(255, 65, 108, 0); }
    }
    
    .result-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    
    .result-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .result-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    .probability-badge {
        display: inline-block;
        background: rgba(0,0,0,0.2);
        padding: 0.75rem 1.5rem;
        border-radius: 30px;
        margin-top: 1rem;
        font-size: 1.2rem;
    }
    
    /* Risk factors */
    .risk-container {
        background: linear-gradient(145deg, #2d2d44, #1a1a2e);
        padding: 1.5rem;
        border-radius: 15px;
        margin-top: 1rem;
    }
    
    .risk-title {
        color: #ffd93d;
        font-size: 1.2rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .risk-item {
        background: rgba(255,193,7,0.15);
        border-left: 4px solid #ffc107;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 10px 10px 0;
        color: #ffd93d;
    }
    
    .risk-safe {
        background: rgba(0,255,136,0.15);
        border-left: 4px solid #00ff88;
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        color: #00ff88;
    }
    
    /* Confidence meter */
    .confidence-container {
        margin-top: 1.5rem;
    }
    
    .confidence-bar {
        height: 12px;
        background: #2d2d44;
        border-radius: 6px;
        overflow: hidden;
        margin: 0.75rem 0;
    }
    
    .confidence-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.5s ease;
    }
    
    /* Input section styling */
    .input-section {
        background: linear-gradient(145deg, #1e1e30, #252542);
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid rgba(255,255,255,0.08);
    }
    
    .section-title {
        color: #00d9ff;
        font-size: 1.1rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Transaction summary */
    .summary-box {
        background: linear-gradient(145deg, #1a1a2e, #0f0c29);
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid rgba(0,217,255,0.2);
        margin-top: 1rem;
    }
    
    .summary-row {
        display: flex;
        justify-content: space-between;
        padding: 0.4rem 0;
        color: rgba(255,255,255,0.85);
    }
    
    .summary-label {
        color: rgba(255,255,255,0.6);
    }
    
    .summary-value {
        color: #00d9ff;
        font-weight: 500;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 1rem 2rem;
        border-radius: 12px;
        font-size: 1.2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 5px 20px rgba(102,126,234,0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(102,126,234,0.5);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: rgba(255,255,255,0.5);
        margin-top: 2rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================================
# LOAD MODEL
# ============================================================================

@st.cache_resource
def load_fraud_model():
    """Load model with caching for performance."""
    try:
        model, metadata = load_model('model')
        return model, metadata, None
    except FileNotFoundError:
        return None, None, "Model not found. Please run `python src/model.py` first to train the model."
    except Exception as e:
        return None, None, f"Error loading model: {str(e)}"


model, metadata, error = load_fraud_model()


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("## 🛡️ Fraud Detection")
    st.markdown("---")
    
    if metadata:
        # Model Information Card
        st.markdown("""
        <div class="model-card">
            <h4>📊 Model Information</h4>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"**Model:** {metadata['model_name']}")
        
        if 'model_size_mb' in metadata:
            st.markdown(f"**Size:** {metadata['model_size_mb']} MB")
        
        st.markdown("---")
        
        # Performance Metrics
        st.markdown("### 📈 Performance Metrics")
        metrics = metadata['metrics']
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
            st.metric("Precision", f"{metrics['precision']:.1%}")
        with col2:
            st.metric("Recall", f"{metrics['recall']:.1%}")
            st.metric("F1 Score", f"{metrics['f1_score']:.2f}")
        
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        
        # Confusion Matrix (if available)
        if 'confusion_matrix' in metadata:
            st.markdown("---")
            st.markdown("### 📋 Test Confusion Matrix")
            cm = metadata['confusion_matrix']
            st.markdown(f"""
            | | Pred Neg | Pred Pos |
            |---|---|---|
            | **Actual Neg** | {cm['tn']:,} | {cm['fp']:,} |
            | **Actual Pos** | {cm['fn']:,} | {cm['tp']:,} |
            """)
        
        st.markdown("---")
        
        # Features
        st.markdown("### 🔧 Features Used")
        st.markdown(f"**{len(metadata['features'])} engineered features**")
        with st.expander("View Features"):
            for feat in metadata['features']:
                st.markdown(f"• `{feat}`")
        
        # Feature Importance (if available)
        if 'feature_importance' in metadata and metadata['feature_importance']:
            st.markdown("---")
            st.markdown("### 🎯 Top Features")
            for i, feat in enumerate(metadata['feature_importance'][:5]):
                if 'importance' in feat:
                    st.markdown(f"{i+1}. `{feat['feature']}`: {feat['importance']:.3f}")
                elif 'coefficient' in feat:
                    st.markdown(f"{i+1}. `{feat['feature']}`: {feat['coefficient']:.3f}")
    else:
        st.warning("⚠️ Model not loaded")
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    This system uses machine learning to detect potentially fraudulent online payment transactions.
    
    **High-Risk Transaction Types:**
    - 🔴 CASH_OUT
    - 🔴 TRANSFER
    
    *Other types (PAYMENT, CASH_IN, DEBIT) have historically shown no fraud.*
    """)


# ============================================================================
# MAIN CONTENT
# ============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>🛡️ Fraud Detection System</h1>
    <p>Advanced Machine Learning for Transaction Security</p>
</div>
""", unsafe_allow_html=True)

if error:
    st.error(f"⚠️ {error}")
    st.info("""
    **To train the model, run:**
    ```bash
    cd src
    python model.py
    ```
    """)
    st.stop()

# Transaction Input Form
st.markdown("## 💳 Transaction Analysis")
st.markdown("Enter transaction details to analyze for potential fraud.")

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-title">👤 Sender Information</div>', unsafe_allow_html=True)
    
    transaction_type = st.selectbox(
        "Transaction Type",
        options=get_transaction_types(),
        index=0,
        help="Select the type of transaction"
    )
    
    # Show warning for high-risk types
    if transaction_type in HIGH_RISK_TYPES:
        st.warning(f"⚠️ **{transaction_type}** is a high-risk transaction type where fraud commonly occurs.")
    
    amount = st.number_input(
        "Transaction Amount ($)",
        min_value=0.0,
        max_value=100000000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
        help="Enter the transaction amount"
    )
    
    old_balance_orig = st.number_input(
        "Sender Balance Before ($)",
        min_value=0.0,
        max_value=100000000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
        help="Sender's account balance before the transaction"
    )
    
    new_balance_orig = st.number_input(
        "Sender Balance After ($)",
        min_value=0.0,
        max_value=100000000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
        help="Sender's account balance after the transaction"
    )

with col2:
    st.markdown('<div class="section-title">👥 Receiver Information</div>', unsafe_allow_html=True)
    
    old_balance_dest = st.number_input(
        "Receiver Balance Before ($)",
        min_value=0.0,
        max_value=100000000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
        help="Receiver's account balance before the transaction"
    )
    
    new_balance_dest = st.number_input(
        "Receiver Balance After ($)",
        min_value=0.0,
        max_value=100000000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
        help="Receiver's account balance after the transaction"
    )
    
    # Transaction Summary
    sender_change = old_balance_orig - new_balance_orig
    receiver_change = new_balance_dest - old_balance_dest
    
    st.markdown("### 📊 Transaction Summary")
    st.markdown(f"""
    <div class="summary-box">
        <div class="summary-row">
            <span class="summary-label">Type:</span>
            <span class="summary-value">{transaction_type}</span>
        </div>
        <div class="summary-row">
            <span class="summary-label">Amount:</span>
            <span class="summary-value">{format_currency(amount)}</span>
        </div>
        <div class="summary-row">
            <span class="summary-label">Sender Change:</span>
            <span class="summary-value">-{format_currency(sender_change)}</span>
        </div>
        <div class="summary-row">
            <span class="summary-label">Receiver Change:</span>
            <span class="summary-value">+{format_currency(receiver_change)}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Analyze Button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_button = st.button("🔍 Analyze Transaction", use_container_width=True)

# Prediction Results
if analyze_button:
    # Validation
    if amount == 0:
        st.warning("Please enter a transaction amount greater than 0.")
        st.stop()
    
    # Engineer features
    features = engineer_features(
        transaction_type,
        amount,
        old_balance_orig,
        new_balance_orig,
        old_balance_dest,
        new_balance_dest
    )
    
    # Make prediction
    prediction, probability = predict_fraud(model, features)
    
    # Get risk factors
    risk_factors = get_risk_factors(
        transaction_type,
        amount,
        old_balance_orig,
        new_balance_orig,
        old_balance_dest,
        new_balance_dest
    )
    
    st.markdown("---")
    st.markdown("## 📊 Analysis Results")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if prediction == 1:
            st.markdown(f"""
            <div class="result-fraud">
                <div class="result-icon">🚨</div>
                <div class="result-title">FRAUD DETECTED</div>
                <div class="result-subtitle">This transaction appears fraudulent</div>
                <div class="probability-badge">
                    Fraud Probability: <strong>{probability*100:.1f}%</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-legitimate">
                <div class="result-icon">✅</div>
                <div class="result-title">LEGITIMATE</div>
                <div class="result-subtitle">This transaction appears safe</div>
                <div class="probability-badge">
                    Fraud Probability: <strong>{probability*100:.1f}%</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        # Risk Factors
        st.markdown("""
        <div class="risk-container">
            <div class="risk-title">⚠️ Risk Factor Analysis</div>
        """, unsafe_allow_html=True)
        
        if risk_factors:
            for factor in risk_factors:
                st.markdown(f'<div class="risk-item">{factor}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-safe">✅ No significant risk factors detected</div>', unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Confidence Level
        st.markdown("### 📈 Risk Assessment")
        
        # Determine risk level
        if probability < 0.2:
            risk_text = "Very Low Risk"
            risk_color = "#00ff88"
        elif probability < 0.4:
            risk_text = "Low Risk"
            risk_color = "#85d67a"
        elif probability < 0.6:
            risk_text = "Medium Risk"
            risk_color = "#ffc107"
        elif probability < 0.8:
            risk_text = "High Risk"
            risk_color = "#ff6b6b"
        else:
            risk_text = "Very High Risk"
            risk_color = "#ff4b2b"
        
        st.markdown(f"""
        <div class="confidence-container">
            <div style="display: flex; justify-content: space-between;">
                <span style="color: rgba(255,255,255,0.7);">Risk Level</span>
                <span style="color: {risk_color}; font-weight: 600;">{risk_text}</span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {probability*100}%; background: {risk_color};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="footer">
    <p>🛡️ <strong>Online Payment Fraud Detection System</strong></p>
    <p>Powered by Machine Learning | Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)