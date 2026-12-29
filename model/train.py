"""
PhishGuard Model Training Script

Trains a LightGBM model for phishing URL detection with:
- Stratified K-fold cross-validation
- Imbalanced dataset handling
- Optuna hyperparameter optimization
- Comprehensive evaluation metrics
"""

import os
import sys
import warnings
import pickle
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve
)
import lightgbm as lgb
import optuna
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from features.url_features import extract_features_from_dataframe

warnings.filterwarnings('ignore')


class PhishingModelTrainer:
    """
    Trains and evaluates a LightGBM model for phishing detection.
    """
    
    def __init__(self, data_path: str, random_state: int = 42):
        """
        Initialize the trainer.
        
        Args:
            data_path: Path to the CSV dataset
            random_state: Random seed for reproducibility
        """
        self.data_path = data_path
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.feature_names = None
        
        # Create directories
        self.models_dir = Path(__file__).parent.parent / 'models'
        self.models_dir.mkdir(exist_ok=True)
        
        self.results_dir = Path(__file__).parent.parent / 'results'
        self.results_dir.mkdir(exist_ok=True)
    
    def load_data(self):
        """Load and prepare the dataset."""
        print("Loading dataset...")
        
        # Load data
        df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Display class distribution
        print("\nClass distribution:")
        print(df['label'].value_counts())
        print(f"Phishing ratio: {(df['label'] == 'phishing').sum() / len(df):.2%}")
        
        return df
    
    def prepare_features(self, df):
        """
        Extract features from URLs.
        
        Args:
            df: DataFrame with 'url' and 'label' columns
            
        Returns:
            X: Feature matrix
            y: Target labels
        """
        print("\nExtracting features from URLs...")
        
        # Extract features
        #X = extract_features_from_dataframe(df, url_column='url')
        #y = (df['label'] == 'phishing').astype(int).values  # Convert to binary labels
        CACHE_FILE = "cached_features.csv"

        if os.path.exists(CACHE_FILE):
            print("Loading cached features...")
            cached_df = pd.read_csv(CACHE_FILE)

            X = cached_df.drop(columns=['label'])
            y = cached_df['label'].values

        else:
            print("Extracting features from URLs...")

            X = extract_features_from_dataframe(df, url_column='url')

            y = (df['label'] == 'phishing').astype(int).values

            cached_df = X.copy()
            cached_df['label'] = y

            cached_df.to_csv(CACHE_FILE, index=False)

            print(f"Features cached to {CACHE_FILE}")
        self.feature_names = X.columns.tolist()
        
        print(f"Features extracted: {X.shape[1]}")
        print(f"Feature names: {self.feature_names[:5]}... (showing first 5)")
        
        # Check for any NaN or infinite values
        if X.isnull().any().any():
            print("Warning: NaN values detected. Filling with 0.")
            X = X.fillna(0)
        
        if np.isinf(X.values).any():
            print("Warning: Infinite values detected. Replacing with large finite values.")
            X = X.replace([np.inf, -np.inf], [1e10, -1e10])
        
        return X.values, y
    
    def split_data(self, X, y, test_size=0.2):
        """
        Split data into train and test sets with stratification.
        
        Args:
            X: Features
            y: Labels
            test_size: Proportion of test set
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        print(f"\nSplitting data (test size: {test_size})...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=y  # Preserve class distribution
        )
        
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        print(f"Train phishing ratio: {y_train.sum() / len(y_train):.2%}")
        print(f"Test phishing ratio: {y_test.sum() / len(y_test):.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def objective(self, trial, X_train, y_train):
        """
        Optuna objective function for hyperparameter tuning.
        
        Args:
            trial: Optuna trial object
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Mean F1 score from cross-validation
        """
        # Define hyperparameter search space
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': self.random_state,
            
            # Optuna suggests these parameters
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }
        
        # Calculate class weights for imbalanced data
        # scale_pos_weight = (number of negative samples) / (number of positive samples)
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        params['scale_pos_weight'] = scale_pos_weight
        
        # Stratified K-Fold cross-validation
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        
        f1_scores = []
        
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            # Create datasets
            train_data = lgb.Dataset(X_tr, label=y_tr)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            # Train model
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
            )
            
            # Predict
            y_pred = (model.predict(X_val) > 0.5).astype(int)
            
            # Calculate F1 score
            f1 = f1_score(y_val, y_pred)
            f1_scores.append(f1)
        
        return np.mean(f1_scores)
    
    def tune_hyperparameters(self, X_train, y_train, n_trials=5):
        """
        Optimize hyperparameters using Optuna.
        
        Args:
            X_train: Training features
            y_train: Training labels
            n_trials: Number of optimization trials
            
        Returns:
            Best parameters dictionary
        """
        print(f"\nStarting hyperparameter optimization ({n_trials} trials)...")
        print("This may take several minutes...\n")
        
        # Create Optuna study
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )
        
        # Optimize
        study.optimize(
            lambda trial: self.objective(trial, X_train, y_train),
            n_trials=n_trials,
            show_progress_bar=True
        )
        
        print(f"\nBest F1 score: {study.best_value:.4f}")
        print("Best parameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
        
        self.best_params = study.best_params
        
        # Save best parameters
        params_path = self.results_dir / 'best_params.json'
        with open(params_path, 'w') as f:
            json.dump(study.best_params, f, indent=2)
        print(f"\nBest parameters saved to: {params_path}")
        
        return study.best_params
    
    def train_final_model(self, X_train, y_train, X_test, y_test, params=None):
        """
        Train the final model with best parameters.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            params: Model parameters (if None, uses best_params)
            
        Returns:
            Trained model
        """
        print("\nTraining final model...")
        
        if params is None:
            params = self.best_params.copy()
        
        # Add fixed parameters
        params['objective'] = 'binary'
        params['metric'] = 'binary_logloss'
        params['boosting_type'] = 'gbdt'
        params['verbosity'] = -1
        params['random_state'] = self.random_state
        
        # Calculate and add scale_pos_weight
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        params['scale_pos_weight'] = scale_pos_weight
        
        print(f"Class imbalance ratio: {scale_pos_weight:.2f}")
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        
        # Train model
        self.model = lgb.train(
            params,
            train_data,
            valid_sets=[test_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),
                lgb.log_evaluation(period=100)
            ]
        )
        
        print("\nModel training completed!")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """
        Comprehensive model evaluation.
        
        Args:
            X_test: Test features
            y_test: Test labels
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Basic metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  ROC AUC:   {roc_auc:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Phishing']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        # Calculate false positive rate at different thresholds
        print("\nFalse Positive Rate at Different Thresholds:")
        thresholds = [0.3, 0.5, 0.7, 0.9]
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba > threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thresh).ravel()
            fpr = fp / (fp + tn)
            recall_thresh = tp / (tp + fn)
            print(f"  Threshold {threshold:.1f}: FPR = {fpr:.4f}, Recall = {recall_thresh:.4f}")
        
        # Save metrics
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc)
        }
        
        metrics_path = self.results_dir / 'metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to: {metrics_path}")
        
        # Plot visualizations
        self._plot_confusion_matrix(cm)
        self._plot_roc_curve(y_test, y_pred_proba)
        self._plot_precision_recall_curve(y_test, y_pred_proba)
        self._plot_feature_importance()
        
    def _plot_confusion_matrix(self, cm):
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Legitimate', 'Phishing'],
                    yticklabels=['Legitimate', 'Phishing'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        
        save_path = self.results_dir / 'confusion_matrix.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
        plt.close()
    
    def _plot_roc_curve(self, y_test, y_pred_proba):
        """Plot ROC curve."""
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = self.results_dir / 'roc_curve.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to: {save_path}")
        plt.close()
    
    def _plot_precision_recall_curve(self, y_test, y_pred_proba):
        """Plot precision-recall curve."""
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = self.results_dir / 'precision_recall_curve.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Precision-recall curve saved to: {save_path}")
        plt.close()
    
    def _plot_feature_importance(self):
        """Plot feature importance."""
        importance = self.model.feature_importance(importance_type='gain')
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Top 20 features
        top_features = feature_importance_df.head(20)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance (Gain)')
        plt.title('Top 20 Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        save_path = self.results_dir / 'feature_importance.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to: {save_path}")
        plt.close()
        
        # Save feature importance to CSV
        csv_path = self.results_dir / 'feature_importance.csv'
        feature_importance_df.to_csv(csv_path, index=False)
        print(f"Feature importance CSV saved to: {csv_path}")
    
    def save_model(self, filename='phishing_model.pkl'):
        """Save the trained model."""
        model_path = self.models_dir / filename
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'params': self.best_params
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nModel saved to: {model_path}")
        return model_path


def main():
    """Main training pipeline."""
    print("="*60)
    print("PHISHGUARD MODEL TRAINING")
    print("="*60)
    
    # Configuration
    DATA_PATH = Path(__file__).parent.parent / 'data' / 'phishing_urls.csv'
    
    if not DATA_PATH.exists():
        print(f"\nError: Dataset not found at {DATA_PATH}")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/hassaanmustafavi/phishing-urls-dataset")
        print("and place it in the data/ directory.")
        return
    
    # Initialize trainer
    trainer = PhishingModelTrainer(data_path=str(DATA_PATH), random_state=42)
    
    # Load data
    df = trainer.load_data()
    
    # Prepare features
    X, y = trainer.prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = trainer.split_data(X, y, test_size=0.2)
    
    # Tune hyperparameters
    best_params = trainer.tune_hyperparameters(X_train, y_train, n_trials=5)
    
    # Train final model
    trainer.train_final_model(X_train, y_train, X_test, y_test, params=best_params)
    
    # Evaluate model
    trainer.evaluate_model(X_test, y_test)
    
    # Save model
    trainer.save_model()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review the results in the results/ directory")
    print("2. Test the model with: python cli/phishguard.py <url>")
    print("3. Start the API with: uvicorn api.app:app --reload")


if __name__ == "__main__":
    main()
