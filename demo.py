#!/usr/bin/env python3
"""
PhishGuard Demo Script

Demonstrates all features of the PhishGuard system:
- Feature extraction
- Model prediction
- SHAP explanations
- CLI functionality
- API capabilities (when running)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from features.url_features import URLFeatureExtractor
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()


def print_header(title):
    """Print a section header."""
    console.print(f"\n{'='*70}", style="bold blue")
    console.print(f"{title}", style="bold blue")
    console.print(f"{'='*70}", style="bold blue")


def demo_feature_extraction():
    """Demonstrate URL feature extraction."""
    print_header("1. URL FEATURE EXTRACTION DEMO")
    
    extractor = URLFeatureExtractor()
    
    # Test URLs
    test_urls = [
        ("https://www.google.com", "Legitimate"),
        ("http://secure-login-verify.suspicious.com/account/update", "Suspicious"),
        ("http://192.168.1.1/admin", "IP Address"),
        ("https://bit.ly/abc123", "URL Shortener")
    ]
    
    for url, description in test_urls:
        console.print(f"\n[bold]URL:[/bold] {url}")
        console.print(f"[dim]Category: {description}[/dim]")
        
        features = extractor.extract_features(url)
        
        # Show top 10 features
        console.print("\n[bold]Top Features:[/bold]")
        table = Table(show_header=True, header_style="bold magenta", box=box.SIMPLE)
        table.add_column("Feature", style="cyan")
        table.add_column("Value", justify="right")
        
        # Sort by value for interesting features
        interesting_features = {
            k: v for k, v in features.items() 
            if v > 0 and k in [
                'url_length', 'num_dots', 'num_suspicious_keywords',
                'is_https', 'has_ip_address', 'is_url_shortener',
                'path_depth', 'url_entropy'
            ]
        }
        
        for feature, value in list(interesting_features.items())[:10]:
            table.add_row(feature, f"{value:.2f}")
        
        console.print(table)
    
    console.print("\n[green]✓ Feature extraction demo complete[/green]")


def demo_model_prediction():
    """Demonstrate model predictions."""
    print_header("2. MODEL PREDICTION DEMO")
    
    model_path = Path(__file__).parent / 'models' / 'phishing_model.pkl'
    
    if not model_path.exists():
        console.print("[red]✗ Model not found![/red]")
        console.print("Please train the model first: python model/train.py")
        return
    
    try:
        import pickle
        from features.url_features import URLFeatureExtractor
        
        # Load model
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        feature_names = model_data['feature_names']
        extractor = URLFeatureExtractor()
        
        console.print("[green]✓ Model loaded successfully[/green]\n")
        
        # Test URLs
        test_urls = [
            "https://www.github.com",
            "http://secure-bank-login-verify.xyz/update",
            "http://192.168.1.100/admin",
            "https://www.wikipedia.org"
        ]
        
        table = Table(title="Prediction Results", show_header=True, 
                     header_style="bold magenta", box=box.ROUNDED)
        table.add_column("URL", style="cyan", no_wrap=False)
        table.add_column("Prediction", justify="center")
        table.add_column("Probability", justify="right")
        table.add_column("Confidence", justify="center")
        
        for url in test_urls:
            # Extract features
            features_dict = extractor.extract_features(url)
            features = np.array([features_dict[name] for name in feature_names])
            features = features.reshape(1, -1)
            
            # Predict
            probability = model.predict(features)[0]
            prediction = "phishing" if probability > 0.5 else "legitimate"
            
            # Confidence
            distance = abs(probability - 0.5)
            if distance >= 0.4:
                confidence = "very high"
                conf_color = "bold green"
            elif distance >= 0.3:
                confidence = "high"
                conf_color = "green"
            elif distance >= 0.15:
                confidence = "medium"
                conf_color = "yellow"
            else:
                confidence = "low"
                conf_color = "red"
            
            # Color-code prediction
            if prediction == "phishing":
                pred_display = f"[red]🚨 PHISHING[/red]"
            else:
                pred_display = f"[green]✅ LEGITIMATE[/green]"
            
            table.add_row(
                url,
                pred_display,
                f"{probability:.2%}",
                f"[{conf_color}]{confidence}[/{conf_color}]"
            )
        
        console.print(table)
        console.print("\n[green]✓ Prediction demo complete[/green]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


def demo_shap_explanation():
    """Demonstrate SHAP explanations."""
    print_header("3. SHAP EXPLAINABILITY DEMO")
    
    model_path = Path(__file__).parent / 'models' / 'phishing_model.pkl'
    
    if not model_path.exists():
        console.print("[red]✗ Model not found![/red]")
        console.print("Please train the model first: python model/train.py")
        return
    
    try:
        from explain.shap_explainer import PhishingExplainer
        from features.url_features import URLFeatureExtractor
        import numpy as np
        
        # Initialize
        explainer = PhishingExplainer(str(model_path))
        explainer.initialize_explainer()
        extractor = URLFeatureExtractor()
        
        console.print("[green]✓ Explainer initialized[/green]\n")
        
        # Test URL
        url = "http://secure-login-verify-account.suspicious.com/update"
        console.print(f"[bold]Analyzing:[/bold] {url}\n")
        
        # Extract features
        features_dict = extractor.extract_features(url)
        features = np.array([features_dict[name] for name in explainer.feature_names])
        features = features.reshape(1, -1)
        
        # Get explanation
        explanation = explainer.explain_prediction(features, top_n=10)
        
        # Display results
        console.print(Panel(
            f"[bold]Prediction:[/bold] [red]{explanation['prediction'].upper()}[/red]\n"
            f"[bold]Probability:[/bold] {explanation['probability']:.2%}\n"
            f"[bold]Confidence:[/bold] {explanation['confidence'].upper()}",
            title="Prediction Summary",
            border_style="red"
        ))
        
        # Top features
        console.print("\n[bold]Top Contributing Features:[/bold]\n")
        
        table = Table(show_header=True, header_style="bold magenta", box=box.ROUNDED)
        table.add_column("#", style="dim", width=3)
        table.add_column("Feature", style="cyan")
        table.add_column("Value", justify="right")
        table.add_column("SHAP Impact", justify="right")
        table.add_column("Effect", justify="center")
        
        for i, feature in enumerate(explanation['top_features'], 1):
            name = feature['feature']
            value = f"{feature['value']:.2f}"
            shap_value = feature['shap_value']
            impact = f"{shap_value:+.4f}"
            
            if shap_value > 0:
                effect = "[red]↑ Phishing[/red]"
            else:
                effect = "[green]↓ Legitimate[/green]"
            
            table.add_row(str(i), name, value, impact, effect)
        
        console.print(table)
        console.print("\n[green]✓ SHAP explanation demo complete[/green]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


def demo_cli_usage():
    """Show CLI usage examples."""
    print_header("4. CLI USAGE EXAMPLES")
    
    examples = [
        ("Single URL prediction", 
         'python cli/phishguard.py "http://example.com"'),
        
        ("Batch prediction",
         'python cli/phishguard.py --batch sample_urls.txt'),
        
        ("Interactive mode",
         'python cli/phishguard.py --interactive'),
        
        ("Without explanation (faster)",
         'python cli/phishguard.py "http://example.com" --no-explanation'),
    ]
    
    table = Table(title="CLI Usage Examples", show_header=True,
                 header_style="bold magenta", box=box.ROUNDED)
    table.add_column("Description", style="cyan")
    table.add_column("Command", style="green")
    
    for desc, cmd in examples:
        table.add_row(desc, cmd)
    
    console.print(table)
    console.print("\n[green]✓ CLI examples displayed[/green]")


def demo_api_usage():
    """Show API usage examples."""
    print_header("5. API USAGE EXAMPLES")
    
    console.print("[bold]Start the API server:[/bold]")
    console.print("[green]uvicorn api.app:app --reload[/green]\n")
    
    console.print("[bold]Then access:[/bold]")
    console.print("  • Interactive docs: [cyan]http://localhost:8000/docs[/cyan]")
    console.print("  • Alternative docs: [cyan]http://localhost:8000/redoc[/cyan]")
    console.print("  • API root: [cyan]http://localhost:8000/[/cyan]\n")
    
    examples = [
        ("Health check",
         "GET /health",
         'curl http://localhost:8000/health'),
        
        ("Predict single URL",
         "POST /predict",
         '''curl -X POST "http://localhost:8000/predict" \\
  -H "Content-Type: application/json" \\
  -d '{"url": "http://example.com", "include_explanation": true}' '''),
        
        ("Batch prediction",
         "POST /predict/batch",
         '''curl -X POST "http://localhost:8000/predict/batch" \\
  -H "Content-Type: application/json" \\
  -d '{"urls": ["http://example.com", "http://test.com"]}' '''),
    ]
    
    for title, endpoint, command in examples:
        console.print(f"\n[bold]{title}[/bold] - [cyan]{endpoint}[/cyan]")
        console.print(Panel(command, border_style="dim"))
    
    console.print("\n[green]✓ API examples displayed[/green]")


def show_project_structure():
    """Show project structure."""
    print_header("PROJECT STRUCTURE")
    
    structure = """
phishing_detection/
├── README.md              # Project overview
├── SETUP.md              # Detailed setup guide
├── requirements.txt      # Dependencies
├── config.py            # Configuration
├── quick_start.sh       # Quick setup script
│
├── data/                # Dataset directory
│   └── phishing_urls.csv
│
├── features/            # Feature engineering
│   ├── __init__.py
│   └── url_features.py  # URL feature extractor
│
├── model/               # Model training
│   └── train.py         # Training pipeline
│
├── explain/             # Explainability
│   ├── __init__.py
│   └── shap_explainer.py # SHAP explanations
│
├── cli/                 # Command-line interface
│   └── phishguard.py    # CLI tool
│
├── api/                 # REST API
│   └── app.py           # FastAPI application
│
├── notebooks/           # Jupyter notebooks
│   └── eda.ipynb        # Exploratory analysis
│
├── tests/               # Unit tests
│   └── test_features.py
│
├── models/              # Saved models
│   └── phishing_model.pkl (created after training)
│
└── results/             # Training results
    ├── metrics.json
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
    """
    
    console.print(Panel(structure, title="Project Structure", 
                       border_style="blue", expand=False))


def main():
    """Run all demos."""
    console.print(Panel(
        "[bold blue]PhishGuard Comprehensive Demo[/bold blue]\n\n"
        "This script demonstrates all features of the PhishGuard system.",
        border_style="blue",
        expand=False
    ))
    
    # Show structure
    show_project_structure()
    
    # Run demos
    demo_feature_extraction()
    demo_model_prediction()
    demo_shap_explanation()
    demo_cli_usage()
    demo_api_usage()
    
    # Final message
    console.print("\n" + "="*70)
    console.print("[bold green]All demos complete![/bold green]")
    console.print("="*70)
    
    console.print("\n[bold]Next steps:[/bold]")
    console.print("1. Train the model: [cyan]python model/train.py[/cyan]")
    console.print("2. Try the CLI: [cyan]python cli/phishguard.py <url>[/cyan]")
    console.print("3. Start the API: [cyan]uvicorn api.app:app --reload[/cyan]")
    console.print("4. Run tests: [cyan]pytest tests/[/cyan]")
    console.print("\nFor more info, see [bold]README.md[/bold] and [bold]SETUP.md[/bold]\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n\n[yellow]Demo interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc()