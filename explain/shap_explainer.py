"""
SHAP Explainability Module

Provides interpretable explanations for phishing predictions using SHAP values.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any
import pickle
from pathlib import Path


class PhishingExplainer:
    """
    Provides SHAP-based explanations for phishing URL predictions.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the explainer with a trained model.
        
        Args:
            model_path: Path to the saved model pickle file
        """
        self.model_path = model_path
        self.model_data = self._load_model()
        self.model = self.model_data['model']
        self.feature_names = self.model_data['feature_names']
        self.explainer = None
        
    def _load_model(self):
        """Load the trained model and metadata."""
        with open(self.model_path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    
    def initialize_explainer(self, background_data: np.ndarray = None):
        """
        Initialize the SHAP explainer.
        
        Args:
            background_data: Background dataset for SHAP (optional)
                           If None, uses a simple tree explainer
        """
        if background_data is not None:
            # Use Tree explainer with background data for better performance
            self.explainer = shap.TreeExplainer(
                self.model,
                background_data,
                feature_perturbation='tree_path_dependent'
            )
        else:
            # Use basic Tree explainer
            self.explainer = shap.TreeExplainer(self.model)
        
        return self.explainer
    
    def explain_prediction(self, features: np.ndarray, 
                          top_n: int = 10) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single prediction.
        
        Args:
            features: Feature vector (1D or 2D array)
            top_n: Number of top features to return
            
        Returns:
            Dictionary containing explanation details
        """
        if self.explainer is None:
            self.initialize_explainer()
        
        # Ensure features is 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Get SHAP values
        shap_values = self.explainer.shap_values(features)
        
        # Get prediction
        prediction_proba = self.model.predict(features)[0]
        prediction = "phishing" if prediction_proba > 0.5 else "legitimate"
        
        # Get base value (expected value)
        base_value = self.explainer.expected_value
        if isinstance(base_value, (list,np.ndarray)):
            base_value = float(base_value[0])
        elif isinstance(base_value, list):
            base_value = float(base_value[0])
        else:
            base_value = float(base_value)        
        
        # Get SHAP values for the first (and only) sample
        if isinstance(shap_values, list):
            # Binary classification returns list of SHAP values
            shap_values_sample = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
        elif hasattr(shap_values, 'values'):
            shap_values_sample = shap_values.values[0]    
        else:
            shap_values_sample = shap_values[0]
        
        # Create feature importance ranking
        feature_impacts = []
        for i, (feature_name, shap_value, feature_value) in enumerate(
            zip(self.feature_names, shap_values_sample, features[0])
        ):
            feature_impacts.append({
                'feature': feature_name,
                'value': float(feature_value),
                'shap_value': float(shap_value),
                'abs_shap_value': abs(float(shap_value))
            })
        
        # Sort by absolute SHAP value (importance)
        feature_impacts.sort(key=lambda x: x['abs_shap_value'], reverse=True)
        
        # Get top features
        top_features = feature_impacts[:top_n]
        
        # Create explanation summary
        explanation = {
            'prediction': prediction,
            'probability': float(prediction_proba),
            'confidence': self._get_confidence_level(prediction_proba),
            'base_value': float(base_value),
            'top_features': top_features,
            'all_features': feature_impacts
        }
        
        return explanation
    
    def explain_batch(self, features: np.ndarray) -> List[Dict[str, Any]]:
        """
        Generate SHAP explanations for multiple predictions.
        
        Args:
            features: Feature matrix (2D array)
            
        Returns:
            List of explanation dictionaries
        """
        explanations = []
        
        for i in range(len(features)):
            explanation = self.explain_prediction(features[i:i+1])
            explanations.append(explanation)
        
        return explanations
    
    def _get_confidence_level(self, probability: float) -> str:
        """
        Determine confidence level based on probability.
        
        Args:
            probability: Prediction probability
            
        Returns:
            Confidence level string
        """
        # Distance from decision boundary (0.5)
        distance = abs(probability - 0.5)
        
        if distance >= 0.4:
            return "very high"
        elif distance >= 0.3:
            return "high"
        elif distance >= 0.15:
            return "medium"
        else:
            return "low"
    
    def format_explanation_text(self, explanation: Dict[str, Any], 
                               top_n: int = 5) -> str:
        """
        Format explanation as human-readable text.
        
        Args:
            explanation: Explanation dictionary from explain_prediction
            top_n: Number of top features to include
            
        Returns:
            Formatted explanation string
        """
        lines = []
        lines.append("=" * 60)
        lines.append("PHISHING DETECTION EXPLANATION")
        lines.append("=" * 60)
        
        # Prediction
        pred = explanation['prediction'].upper()
        prob = explanation['probability']
        conf = explanation['confidence'].upper()
        
        lines.append(f"\nPrediction: {pred}")
        lines.append(f"Probability: {prob:.2%}")
        lines.append(f"Confidence: {conf}")
        
        # Top features
        lines.append(f"\nTop {top_n} Contributing Features:")
        lines.append("-" * 60)
        
        for i, feature in enumerate(explanation['top_features'][:top_n], 1):
            name = feature['feature']
            value = feature['value']
            shap_val = feature['shap_value']
            
            # Determine direction
            direction = "increases" if shap_val > 0 else "decreases"
            impact = "PHISHING" if shap_val > 0 else "LEGITIMATE"
            
            lines.append(f"{i}. {name}")
            lines.append(f"   Value: {value:.2f}")
            lines.append(f"   Impact: {direction} {impact} likelihood (SHAP: {shap_val:+.4f})")
            lines.append("")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def plot_waterfall(self, explanation: Dict[str, Any], 
                      max_display: int = 20,
                      save_path: str = None):
        """
        Create a SHAP waterfall plot showing feature contributions.
        
        Args:
            explanation: Explanation dictionary from explain_prediction
            max_display: Maximum number of features to display
            save_path: Optional path to save the plot
        """
        # Extract data for waterfall plot
        top_features = explanation['top_features'][:max_display]
        
        feature_names = [f['feature'] for f in top_features]
        shap_values = [f['shap_value'] for f in top_features]
        feature_values = [f['value'] for f in top_features]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, max(6, len(top_features) * 0.3)))
        
        # Calculate cumulative sum for waterfall
        base_value = explanation['base_value']
        cumsum = [base_value]
        for sv in shap_values:
            cumsum.append(cumsum[-1] + sv)
        
        # Plot bars
        colors = ['red' if sv > 0 else 'blue' for sv in shap_values]
        
        y_pos = np.arange(len(feature_names))
        ax.barh(y_pos, shap_values, color=colors, alpha=0.7)
        
        # Formatting
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{name} = {val:.2f}" for name, val in zip(feature_names, feature_values)])
        ax.set_xlabel('SHAP Value (impact on prediction)')
        ax.set_title('Feature Contributions to Prediction')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Waterfall plot saved to: {save_path}")
        
        return fig
    
    def plot_force(self, explanation: Dict[str, Any], 
                  matplotlib: bool = True,
                  save_path: str = None):
        """
        Create a SHAP force plot.
        
        Args:
            explanation: Explanation dictionary from explain_prediction
            matplotlib: Whether to use matplotlib (True) or interactive plot (False)
            save_path: Optional path to save the plot
        """
        # This is a simplified force plot representation
        # For full interactive SHAP force plots, you'd need to use shap.force_plot directly
        
        fig, ax = plt.subplots(figsize=(12, 3))
        
        top_features = explanation['top_features'][:10]
        
        # Separate positive and negative contributions
        pos_features = [f for f in top_features if f['shap_value'] > 0]
        neg_features = [f for f in top_features if f['shap_value'] < 0]
        
        # Plot
        y_pos = 0
        x_offset = explanation['base_value']
        
        # Positive contributions (push towards phishing)
        for f in pos_features:
            width = f['shap_value']
            ax.barh(y_pos, width, left=x_offset, color='red', alpha=0.7, 
                   label=f"{f['feature']}={f['value']:.2f}")
            x_offset += width
        
        # Reset for negative contributions
        x_offset = explanation['base_value']
        for f in neg_features:
            width = abs(f['shap_value'])
            ax.barh(y_pos, width, left=x_offset - width, color='blue', alpha=0.7,
                   label=f"{f['feature']}={f['value']:.2f}")
            x_offset -= width
        
        # Add base value and prediction markers
        ax.axvline(x=explanation['base_value'], color='gray', 
                  linestyle='--', label=f"Base value: {explanation['base_value']:.3f}")
        ax.axvline(x=explanation['probability'], color='black', 
                  linestyle='-', linewidth=2, label=f"Prediction: {explanation['probability']:.3f}")
        
        ax.set_xlim([0, 1])
        ax.set_ylim([-0.5, 0.5])
        ax.set_xlabel('Output value')
        ax.set_title('Force Plot: Feature Contributions')
        ax.set_yticks([])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Force plot saved to: {save_path}")
        
        return fig
    
    def get_feature_importance_summary(self, X: np.ndarray, 
                                      sample_size: int = 1000) -> pd.DataFrame:
        """
        Get overall feature importance summary from a dataset.
        
        Args:
            X: Feature matrix
            sample_size: Number of samples to use for SHAP calculation
            
        Returns:
            DataFrame with feature importance statistics
        """
        if self.explainer is None:
            self.initialize_explainer()
        
        # Sample data if too large
        if len(X) > sample_size:
            indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(X_sample)
        
        # Handle binary classification
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        
        # Calculate mean absolute SHAP value for each feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Create summary DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'mean_abs_shap': mean_abs_shap
        }).sort_values('mean_abs_shap', ascending=False)
        
        return importance_df


def demo_explainer():
    """Demonstrate the explainer functionality."""
    from pathlib import Path
    
    # Paths
    model_path = Path(__file__).parent.parent / 'models' / 'phishing_model.pkl'
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using: python model/train.py")
        return
    
    print("Loading model and initializing explainer...")
    explainer = PhishingExplainer(str(model_path))
    explainer.initialize_explainer()
    
    print("Explainer ready!")
    print(f"Features: {len(explainer.feature_names)}")
    
    # Example: Create dummy features for demonstration
    # In practice, you'd extract features from a real URL
    example_features = np.random.rand(1, len(explainer.feature_names))
    
    print("\nGenerating explanation for example URL...")
    explanation = explainer.explain_prediction(example_features)
    
    # Print formatted explanation
    print(explainer.format_explanation_text(explanation))


if __name__ == "__main__":
    demo_explainer()