"""
Utility functions for Online Payment Fraud Detection.

Contains helper functions for feature engineering, prediction, and model loading.
"""

import numpy as np
import pickle
import json
import os

# High risk transaction types (where fraud actually occurs)
HIGH_RISK_TYPES = ['CASH_OUT', 'TRANSFER']

# Transaction types for one-hot encoding
TRANSACTION_TYPES = ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']


def engineer_features(
    transaction_type: str,
    amount: float,
    old_balance_orig: float,
    new_balance_orig: float,
    old_balance_dest: float,
    new_balance_dest: float
) -> np.ndarray:
    """
    Engineer features from raw transaction data for model prediction.
    
    Args:
        transaction_type: Type of transaction
        amount: Transaction amount
        old_balance_orig: Sender's balance before transaction
        new_balance_orig: Sender's balance after transaction
        old_balance_dest: Receiver's balance before transaction
        new_balance_dest: Receiver's balance after transaction
    
    Returns:
        NumPy array of engineered features matching training format
    """
    # Calculate balance differences
    balance_diff_orig = old_balance_orig - new_balance_orig
    balance_diff_dest = new_balance_dest - old_balance_dest
    
    # Zero balance flag
    is_orig_balance_zero = 1 if new_balance_orig == 0 else 0
    
    # Amount to balance ratio
    if old_balance_orig > 0:
        amount_to_balance_ratio = min(amount / old_balance_orig, 10)  # Cap at 10
    else:
        amount_to_balance_ratio = 0
    
    # High risk type flag
    is_high_risk = 1 if transaction_type in HIGH_RISK_TYPES else 0
    
    # One-hot encode transaction type (CASH_IN is reference, so all zeros)
    type_cash_out = 1 if transaction_type == 'CASH_OUT' else 0
    type_payment = 1 if transaction_type == 'PAYMENT' else 0
    type_transfer = 1 if transaction_type == 'TRANSFER' else 0
    type_debit = 1 if transaction_type == 'DEBIT' else 0
    
    # Feature order MUST match model training
    # ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest',
    #  'balance_diff_orig', 'balance_diff_dest', 'is_orig_balance_zero',
    #  'amount_to_balance_ratio', 'is_high_risk_type',
    #  'type_CASH_OUT', 'type_PAYMENT', 'type_TRANSFER', 'type_DEBIT']
    
    features = np.array([[
        amount,
        old_balance_orig,
        new_balance_orig,
        old_balance_dest,
        new_balance_dest,
        balance_diff_orig,
        balance_diff_dest,
        is_orig_balance_zero,
        amount_to_balance_ratio,
        is_high_risk,
        type_cash_out,
        type_payment,
        type_transfer,
        type_debit
    ]], dtype=np.float32)
    
    return features


def load_model(model_dir: str = 'model'):
    """
    Load the trained model and its metadata.
    
    Args:
        model_dir: Directory containing model files
    
    Returns:
        Tuple of (model, metadata)
    """
    model_path = os.path.join(model_dir, 'best_model.pkl')
    metadata_path = os.path.join(model_dir, 'model_info.json')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return model, metadata


def predict_fraud(model, features: np.ndarray) -> tuple:
    """
    Make fraud prediction with probability.
    
    Args:
        model: Trained classification model
        features: Engineered feature array
    
    Returns:
        Tuple of (prediction, probability)
    """
    prediction = model.predict(features)[0]
    
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(features)[0]
        fraud_probability = proba[1]  # Probability of fraud class
    else:
        fraud_probability = float(prediction)
    
    return prediction, fraud_probability


def get_risk_factors(
    transaction_type: str,
    amount: float,
    old_balance_orig: float,
    new_balance_orig: float,
    old_balance_dest: float,
    new_balance_dest: float
) -> list:
    """
    Analyze transaction for risk factors.
    
    Args:
        All transaction parameters
    
    Returns:
        List of identified risk factors
    """
    risk_factors = []
    
    # Check transaction type
    if transaction_type in HIGH_RISK_TYPES:
        risk_factors.append(f"⚠️ High-risk transaction type: {transaction_type}")
    
    # Check if sender balance becomes zero
    if new_balance_orig == 0 and old_balance_orig > 0:
        risk_factors.append("⚠️ Sender account drained to zero")
    
    # Check if amount equals old balance (full withdrawal)
    if abs(amount - old_balance_orig) < 0.01 and old_balance_orig > 0:
        risk_factors.append("⚠️ Transaction amount equals entire balance")
    
    # Check for suspicious balance mismatch
    expected_new_balance = old_balance_orig - amount
    if abs(new_balance_orig - expected_new_balance) > 0.01 and expected_new_balance > 0:
        risk_factors.append("⚠️ Balance mismatch detected")
    
    # Check for large transaction relative to balance
    if old_balance_orig > 0 and amount / old_balance_orig > 0.9:
        risk_factors.append("⚠️ Transaction exceeds 90% of account balance")
    
    # Check destination balance increase matches amount
    dest_increase = new_balance_dest - old_balance_dest
    if abs(dest_increase - amount) > 0.01 and dest_increase > 0:
        risk_factors.append("⚠️ Receiver balance increase doesn't match transaction amount")
    
    return risk_factors


def format_currency(amount: float) -> str:
    """Format amount as currency string."""
    return f"${amount:,.2f}"


def get_transaction_types() -> list:
    """Return list of available transaction types."""
    return TRANSACTION_TYPES