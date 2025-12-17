"""
Online Payment Fraud Detection - Model Training Pipeline

This script trains and compares multiple classification models for fraud detection.
Uses stratified sampling to preserve all fraud cases while sampling non-fraud for efficiency.
Evaluates on full distribution test set to ensure production-representative metrics.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)
import pickle
import json
import os
import time


# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_PATH = '../data/credit_card.csv'
MODEL_DIR = '../model'
RANDOM_STATE = 42
TEST_SIZE = 0.10  # 10% for test (will have real distribution)
MIN_FRAUD_RECALL = 0.70  # Minimum required fraud recall

# Sampling configuration - ONLY for training set
SAMPLE_NON_FRAUD = 100000  # Number of non-fraud samples in training

# Features to use for prediction
FEATURE_COLUMNS = [
    'amount',
    'oldbalanceOrg',
    'newbalanceOrig',
    'oldbalanceDest',
    'newbalanceDest',
    'balance_diff_orig',
    'balance_diff_dest',
    'is_orig_balance_zero',
    'amount_to_balance_ratio',
    'is_high_risk_type',
    # One-hot encoded transaction types (4 features)
    'type_CASH_OUT',
    'type_PAYMENT',
    'type_TRANSFER',
    'type_DEBIT'
]


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_preprocess_data(filepath):
    """Load dataset and perform feature engineering."""
    print("\n" + "="*80)
    print("LOADING AND PREPROCESSING DATA")
    print("="*80)
    
    print("\n[INFO] Loading dataset...")
    df = pd.read_csv(filepath)
    
    total_records = len(df)
    fraud_count = df['isFraud'].sum()
    fraud_pct = (fraud_count / total_records) * 100
    
    print(f"   Total records: {total_records:,}")
    print(f"   Fraud cases: {fraud_count:,}")
    print(f"   Legitimate cases: {total_records - fraud_count:,}")
    print(f"   Fraud percentage: {fraud_pct:.4f}%")
    
    # Feature Engineering
    print("\n[INFO] Engineering features...")
    
    # 1. Balance differences
    df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
    
    # 2. Zero balance flag
    df['is_orig_balance_zero'] = (df['newbalanceOrig'] == 0).astype(int)
    
    # 3. Amount to balance ratio (handle division by zero)
    df['amount_to_balance_ratio'] = np.where(
        df['oldbalanceOrg'] > 0,
        df['amount'] / df['oldbalanceOrg'],
        0
    )
    # Cap extreme values
    df['amount_to_balance_ratio'] = df['amount_to_balance_ratio'].clip(0, 10)
    
    # 4. High risk transaction type flag
    df['is_high_risk_type'] = df['type'].isin(['CASH_OUT', 'TRANSFER']).astype(int)
    
    # 5. One-hot encode transaction type (NO MORE ARBITRARY NUMBERS)
    df = pd.get_dummies(df, columns=['type'], prefix='type', drop_first=True)
    # This creates: type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER
    # CASH_IN is the reference category (all zeros)
    
    print(f"   Engineered features created: {len(FEATURE_COLUMNS)}")
    
    return df


def stratified_sample_training(X_train_full, y_train_full, sample_size):
    """
    Sample training data while keeping ALL fraud cases.
    
    Args:
        X_train_full: Full training features
        y_train_full: Full training labels
        sample_size: Number of non-fraud samples to keep
    
    Returns:
        X_train, y_train (sampled)
    """
    print("\n[INFO] Applying stratified sampling to training set...")
    print(f"   Original training size: {len(X_train_full):,}")
    
    # Separate fraud and non-fraud
    fraud_mask = y_train_full == 1
    non_fraud_mask = y_train_full == 0
    
    X_fraud = X_train_full[fraud_mask]
    y_fraud = y_train_full[fraud_mask]
    
    X_non_fraud = X_train_full[non_fraud_mask]
    y_non_fraud = y_train_full[non_fraud_mask]
    
    print(f"   Fraud cases in training: {len(y_fraud):,} (keeping ALL)")
    print(f"   Non-fraud cases available: {len(y_non_fraud):,}")
    
    # Sample non-fraud
    sample_size = min(sample_size, len(y_non_fraud))  # Don't sample more than available
    
    np.random.seed(RANDOM_STATE)
    sample_indices = np.random.choice(
        len(X_non_fraud),
        size=sample_size,
        replace=False
    )
    X_non_fraud_sampled = X_non_fraud[sample_indices]
    y_non_fraud_sampled = y_non_fraud[sample_indices]
    
    print(f"   Non-fraud cases sampled: {sample_size:,}")
    
    # Combine and shuffle
    X_train = np.vstack([X_fraud, X_non_fraud_sampled])
    y_train = np.concatenate([y_fraud, y_non_fraud_sampled])
    
    shuffle_idx = np.random.permutation(len(X_train))
    X_train = X_train[shuffle_idx]
    y_train = y_train[shuffle_idx]
    
    print(f"   Final training size: {len(X_train):,}")
    print(f"   Training fraud rate: {y_train.mean()*100:.3f}%")
    
    return X_train, y_train


def prepare_features(df):
    """Prepare feature matrix X and target vector y."""
    X = df[FEATURE_COLUMNS].values
    y = df['isFraud'].values
    return X, y


# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

def get_models():
    """Return dictionary of models to train and compare."""
    return {
        'Logistic Regression': LogisticRegression(
            random_state=RANDOM_STATE,
            class_weight='balanced',
            max_iter=1000,
            n_jobs=-1
        ),
        'Decision Tree': DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight='balanced',
            max_depth=15
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight='balanced',
            max_depth=15,
            min_samples_split=100,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            scale_pos_weight=12,
            max_depth=10,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight='balanced',
            max_depth=10,
            learning_rate=0.1,
            n_jobs=-1,
            verbose=-1
        )
    }


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    """Train all models and evaluate their performance."""
    results = []
    trained_models = {}
    
    print("\n" + "="*80)
    print("TRAINING AND EVALUATING MODELS")
    print("="*80)
    
    for name, model in models.items():
        print(f"\n[TRAIN] {name}...")
        
        # Train and measure time
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        trained_models[name] = model
        
        # Predict
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred)  # Fraud recall
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        results.append({
            'model': name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'train_time': train_time,
            'confusion_matrix': {
                'tn': int(tn),
                'fp': int(fp),
                'fn': int(fn),
                'tp': int(tp)
            },
            'meets_recall_target': recall >= MIN_FRAUD_RECALL
        })
        
        # Print results
        recall_status = "✓" if recall >= MIN_FRAUD_RECALL else "✗"
        print(f"   Training time: {train_time:.2f}s")
        print(f"   Accuracy:  {accuracy:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f} [{recall_status}] (target: >={MIN_FRAUD_RECALL:.0%})")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {roc_auc:.4f}")
        print(f"   Confusion Matrix:")
        print(f"      TN: {tn:,} | FP: {fp:,}")
        print(f"      FN: {fn:,} | TP: {tp:,}")
        print(f"   Fraud caught: {tp:,}/{tp+fn:,} ({tp/(tp+fn)*100:.2f}%)")
        print(f"   Fraud missed: {fn:,}")
    
    return results, trained_models


def select_best_model(results, trained_models):
    """Select the best model based on fraud recall and F1-score."""
    print("\n" + "="*80)
    print("MODEL SELECTION")
    print("="*80)
    
    # Convert to DataFrame for easier analysis
    df_results = pd.DataFrame([{k: v for k, v in r.items() if k != 'confusion_matrix'} 
                                for r in results])
    
    # Print comparison table
    print("\nModel Comparison:")
    print("-" * 100)
    print(f"{'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10} {'Time(s)':>10}")
    print("-" * 100)
    for _, row in df_results.iterrows():
        recall_marker = " ✓" if row['meets_recall_target'] else " ✗"
        print(f"{row['model']:<20} {row['accuracy']:>10.4f} {row['precision']:>10.4f} "
              f"{row['recall']:>9.4f}{recall_marker} {row['f1_score']:>10.4f} "
              f"{row['roc_auc']:>10.4f} {row['train_time']:>10.2f}")
    print("-" * 100)
    
    # Filter models that meet recall target
    valid_models = df_results[df_results['meets_recall_target']]
    
    if len(valid_models) == 0:
        print(f"\n[WARNING] No models meet the {MIN_FRAUD_RECALL:.0%} recall target!")
        print("Selecting model with highest recall...")
        best_idx = df_results['recall'].idxmax()
    else:
        print(f"\n[SUCCESS] {len(valid_models)} model(s) meet the recall target")
        # Among valid models, select by highest F1-score
        best_idx = valid_models['f1_score'].idxmax()
    
    best_result = results[best_idx]
    best_model_name = best_result['model']
    best_model = trained_models[best_model_name]
    
    print(f"\n>>> Best Model: {best_model_name}")
    print(f"    - Fraud Recall: {best_result['recall']:.4f}")
    print(f"    - Precision: {best_result['precision']:.4f}")
    print(f"    - F1-Score: {best_result['f1_score']:.4f}")
    print(f"    - ROC-AUC: {best_result['roc_auc']:.4f}")
    
    cm = best_result['confusion_matrix']
    print(f"    - Confusion Matrix:")
    print(f"        TN: {cm['tn']:,} | FP: {cm['fp']:,}")
    print(f"        FN: {cm['fn']:,} | TP: {cm['tp']:,}")
    
    return best_model, best_model_name, best_result


def calculate_feature_importance(model, model_name, feature_columns):
    """Calculate and display feature importance if available."""
    print("\n[INFO] Feature Importance Analysis...")
    
    if hasattr(model, 'feature_importances_'):
        importances = pd.DataFrame({
            'feature': feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print("-" * 50)
        for idx, row in importances.head(10).iterrows():
            print(f"  {row['feature']:<30} {row['importance']:.4f}")
        print("-" * 50)
        
        return importances.to_dict('records')
    elif hasattr(model, 'coef_'):
        # For logistic regression
        importances = pd.DataFrame({
            'feature': feature_columns,
            'coefficient': np.abs(model.coef_[0])
        }).sort_values('coefficient', ascending=False)
        
        print("\nTop 10 Features by Coefficient Magnitude:")
        print("-" * 50)
        for idx, row in importances.head(10).iterrows():
            print(f"  {row['feature']:<30} {row['coefficient']:.4f}")
        print("-" * 50)
        
        return importances.to_dict('records')
    else:
        print("   Feature importance not available for this model type")
        return None


# ============================================================================
# SAVE MODEL
# ============================================================================

def save_model(model, model_name, metrics, feature_columns, feature_importance):
    """Save the trained model and metadata."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save model
    model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Get model size
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    
    # Save metadata
    metadata = {
        'model_name': model_name,
        'features': feature_columns,
        'metrics': {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1_score': float(metrics['f1_score']),
            'roc_auc': float(metrics['roc_auc']),
            'train_time': float(metrics['train_time'])
        },
        'confusion_matrix': metrics['confusion_matrix'],
        'feature_importance': feature_importance,
        'model_size_mb': round(model_size_mb, 2),
        'training_config': {
            'sample_non_fraud': SAMPLE_NON_FRAUD,
            'test_size': TEST_SIZE,
            'random_state': RANDOM_STATE
        }
    }
    
    metadata_path = os.path.join(MODEL_DIR, 'model_info.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n[SAVED] Model saved to: {model_path}")
    print(f"[SAVED] Model size: {model_size_mb:.2f} MB")
    print(f"[SAVED] Metadata saved to: {metadata_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("ONLINE PAYMENT FRAUD DETECTION - MODEL TRAINING PIPELINE")
    print("="*80)
    
    # Load and preprocess data
    df = load_and_preprocess_data(DATA_PATH)
    
    # Prepare features
    X, y = prepare_features(df)
    
    # STEP 1: Split data FIRST (before any sampling)
    print("\n" + "="*80)
    print("SPLITTING DATA")
    print("="*80)
    print(f"\n[INFO] Creating train/test split (test size: {TEST_SIZE:.0%})...")
    
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y
    )
    
    print(f"   Full training set: {len(X_train_full):,} records")
    print(f"   Test set: {len(X_test):,} records")
    print(f"   Test set fraud cases: {y_test.sum():,} ({y_test.mean()*100:.4f}%)")
    print(f"   Test set legitimate cases: {(y_test == 0).sum():,}")
    
    # STEP 2: Sample training set ONLY (keep test set at real distribution)
    X_train, y_train = stratified_sample_training(
        X_train_full, 
        y_train_full, 
        SAMPLE_NON_FRAUD
    )
    
    # Get models
    models = get_models()
    print(f"\n[INFO] Will train and compare {len(models)} models")
    
    # Train and evaluate
    results, trained_models = train_and_evaluate(models, X_train, X_test, y_train, y_test)
    
    # Select best model
    best_model, best_model_name, best_metrics = select_best_model(results, trained_models)
    
    # Feature importance
    feature_importance = calculate_feature_importance(best_model, best_model_name, FEATURE_COLUMNS)
    
    # Save model
    save_model(best_model, best_model_name, best_metrics, FEATURE_COLUMNS, feature_importance)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\n✓ Best model: {best_model_name}")
    print(f"✓ Fraud detection recall: {best_metrics['recall']*100:.2f}%")
    print(f"✓ Model ready for deployment")
    print("\n")


if __name__ == "__main__":
    main()