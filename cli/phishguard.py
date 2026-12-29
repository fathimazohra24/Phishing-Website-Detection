#!/usr/bin/env python3
"""
PhishGuard CLI - Command-line interface for phishing URL detection

Usage:
    python phishguard.py <url>
    python phishguard.py --batch urls.txt
    python phishguard.py --interactive
"""

import sys
import argparse
from pathlib import Path
import pickle
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from features.url_features import URLFeatureExtractor
from explain.shap_explainer import PhishingExplainer

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import track
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Note: Install 'rich' for better formatting: pip install rich")


class PhishGuardCLI:
    """Command-line interface for PhishGuard."""
    
    def __init__(self, model_path: str):
        """
        Initialize the CLI with a trained model.
        
        Args:
            model_path: Path to the saved model
        """
        self.model_path = model_path
        self.model_data = self._load_model()
        self.model = self.model_data['model']
        self.feature_names = self.model_data['feature_names']
        self.feature_extractor = URLFeatureExtractor()
        self.explainer = PhishingExplainer(model_path)
        self.explainer.initialize_explainer()
        
        if RICH_AVAILABLE:
            self.console = Console()
    
    def _load_model(self):
        """Load the trained model."""
        with open(self.model_path, 'rb') as f:
            return pickle.load(f)
    
    def predict_url(self, url: str, show_explanation: bool = True) -> dict:
        """
        Predict whether a URL is phishing.
        
        Args:
            url: URL to analyze
            show_explanation: Whether to include SHAP explanation
            
        Returns:
            Dictionary with prediction results
        """
        # Extract features
        features_dict = self.feature_extractor.extract_features(url)
        
        # Convert to array in correct order
        features = np.array([features_dict[name] for name in self.feature_names])
        features = features.reshape(1, -1)
        
        # Get prediction
        probability = self.model.predict(features)[0]
        prediction = "phishing" if probability > 0.5 else "legitimate"
        
        result = {
            'url': url,
            'prediction': prediction,
            'probability': float(probability),
            'confidence': self._get_confidence(probability)
        }
        
        # Get explanation if requested
        if show_explanation:
            explanation = self.explainer.explain_prediction(features, top_n=10)
            result['explanation'] = explanation
        
        return result
    
    def _get_confidence(self, probability: float) -> str:
        """Get confidence level from probability."""
        distance = abs(probability - 0.5)
        if distance >= 0.4:
            return "very high"
        elif distance >= 0.3:
            return "high"
        elif distance >= 0.15:
            return "medium"
        else:
            return "low"
    
    def display_result(self, result: dict):
        """Display prediction result."""
        if RICH_AVAILABLE:
            self._display_result_rich(result)
        else:
            self._display_result_plain(result)
    
    def _display_result_rich(self, result: dict):
        """Display result using Rich library."""
        # Determine color based on prediction
        if result['prediction'] == 'phishing':
            color = "red"
            icon = "🚨"
        else:
            color = "green"
            icon = "✅"
        
        # Create main info panel
        info_text = f"""
[bold]URL:[/bold] {result['url']}

[bold]Prediction:[/bold] [{color}]{icon} {result['prediction'].upper()}[/{color}]
[bold]Probability:[/bold] {result['probability']:.2%}
[bold]Confidence:[/bold] {result['confidence'].upper()}
        """
        
        panel = Panel(
            info_text.strip(),
            title="[bold]PhishGuard Analysis[/bold]",
            border_style=color
        )
        
        self.console.print(panel)
        
        # Display explanation if available
        if 'explanation' in result and result['explanation']:
            self.console.print("\n[bold]Top Contributing Features:[/bold]\n")
            
            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("#", style="dim", width=3)
            table.add_column("Feature", style="cyan")
            table.add_column("Value", justify="right")
            table.add_column("Impact", justify="right")
            table.add_column("Effect", justify="center")
            
            for i, feature in enumerate(result['explanation']['top_features'][:10], 1):
                name = feature['feature']
                value = f"{feature['value']:.2f}"
                shap_value = feature['shap_value']
                impact = f"{shap_value:+.4f}"
                
                # Determine effect
                if shap_value > 0:
                    effect = "[red]↑ Phishing[/red]"
                else:
                    effect = "[green]↓ Legitimate[/green]"
                
                table.add_row(str(i), name, value, impact, effect)
            
            self.console.print(table)
    
    def _display_result_plain(self, result: dict):
        """Display result in plain text."""
        print("\n" + "=" * 70)
        print("PHISHGUARD ANALYSIS")
        print("=" * 70)
        
        print(f"\nURL: {result['url']}")
        print(f"\nPrediction: {result['prediction'].upper()}")
        print(f"Probability: {result['probability']:.2%}")
        print(f"Confidence: {result['confidence'].upper()}")
        
        if 'explanation' in result and result['explanation']:
            print("\n" + "-" * 70)
            print("TOP CONTRIBUTING FEATURES")
            print("-" * 70)
            
            for i, feature in enumerate(result['explanation']['top_features'][:10], 1):
                name = feature['feature']
                value = feature['value']
                shap_value = feature['shap_value']
                effect = "↑ Phishing" if shap_value > 0 else "↓ Legitimate"
                
                print(f"\n{i}. {name}")
                print(f"   Value: {value:.2f}")
                print(f"   Impact: {shap_value:+.4f} ({effect})")
        
        print("\n" + "=" * 70 + "\n")
    
    def batch_predict(self, urls: list, show_progress: bool = True):
        """
        Predict multiple URLs.
        
        Args:
            urls: List of URLs to analyze
            show_progress: Whether to show progress bar
            
        Returns:
            List of result dictionaries
        """
        results = []
        
        if show_progress and RICH_AVAILABLE:
            urls_iter = track(urls, description="Analyzing URLs...")
        else:
            urls_iter = urls
            if show_progress:
                print(f"Analyzing {len(urls)} URLs...")
        
        for url in urls_iter:
            try:
                result = self.predict_url(url, show_explanation=False)
                results.append(result)
            except Exception as e:
                results.append({
                    'url': url,
                    'error': str(e)
                })
        
        return results
    
    def display_batch_results(self, results: list):
        """Display batch prediction results."""
        if RICH_AVAILABLE:
            self._display_batch_results_rich(results)
        else:
            self._display_batch_results_plain(results)
    
    def _display_batch_results_rich(self, results: list):
        """Display batch results using Rich."""
        table = Table(title="Batch Analysis Results", show_header=True, header_style="bold magenta")
        
        table.add_column("#", style="dim", width=4)
        table.add_column("URL", style="cyan", no_wrap=False)
        table.add_column("Prediction", justify="center")
        table.add_column("Probability", justify="right")
        table.add_column("Confidence", justify="center")
        
        for i, result in enumerate(results, 1):
            if 'error' in result:
                table.add_row(
                    str(i),
                    result['url'],
                    "[red]ERROR[/red]",
                    "-",
                    "-"
                )
            else:
                pred = result['prediction']
                prob = f"{result['probability']:.2%}"
                conf = result['confidence']
                
                if pred == 'phishing':
                    pred_display = "[red]🚨 PHISHING[/red]"
                else:
                    pred_display = "[green]✅ LEGITIMATE[/green]"
                
                table.add_row(str(i), result['url'], pred_display, prob, conf)
        
        self.console.print(table)
        
        # Summary
        phishing_count = sum(1 for r in results if r.get('prediction') == 'phishing')
        legitimate_count = sum(1 for r in results if r.get('prediction') == 'legitimate')
        error_count = sum(1 for r in results if 'error' in r)
        
        summary = f"""
[bold]Summary:[/bold]
  Total URLs: {len(results)}
  Phishing: [red]{phishing_count}[/red]
  Legitimate: [green]{legitimate_count}[/green]
  Errors: {error_count}
        """
        
        self.console.print(Panel(summary.strip(), title="Batch Analysis Summary"))
    
    def _display_batch_results_plain(self, results: list):
        """Display batch results in plain text."""
        print("\n" + "=" * 70)
        print("BATCH ANALYSIS RESULTS")
        print("=" * 70 + "\n")
        
        for i, result in enumerate(results, 1):
            if 'error' in result:
                print(f"{i}. {result['url']}")
                print(f"   ERROR: {result['error']}\n")
            else:
                print(f"{i}. {result['url']}")
                print(f"   Prediction: {result['prediction'].upper()}")
                print(f"   Probability: {result['probability']:.2%}")
                print(f"   Confidence: {result['confidence']}\n")
        
        # Summary
        phishing_count = sum(1 for r in results if r.get('prediction') == 'phishing')
        legitimate_count = sum(1 for r in results if r.get('prediction') == 'legitimate')
        error_count = sum(1 for r in results if 'error' in r)
        
        print("=" * 70)
        print(f"SUMMARY: {len(results)} URLs | Phishing: {phishing_count} | "
              f"Legitimate: {legitimate_count} | Errors: {error_count}")
        print("=" * 70 + "\n")
    
    def interactive_mode(self):
        """Run in interactive mode."""
        if RICH_AVAILABLE:
            self.console.print(Panel(
                "[bold]PhishGuard Interactive Mode[/bold]\n"
                "Enter URLs to analyze. Type 'quit' or 'exit' to stop.",
                border_style="blue"
            ))
        else:
            print("\n" + "=" * 70)
            print("PHISHGUARD INTERACTIVE MODE")
            print("Enter URLs to analyze. Type 'quit' or 'exit' to stop.")
            print("=" * 70 + "\n")
        
        while True:
            try:
                url = input("\nEnter URL: ").strip()
                
                if url.lower() in ['quit', 'exit', 'q']:
                    print("\nGoodbye!")
                    break
                
                if not url:
                    continue
                
                result = self.predict_url(url)
                self.display_result(result)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="PhishGuard - Phishing URL Detection CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "http://suspicious-site.com/login"
  %(prog)s --batch urls.txt
  %(prog)s --interactive
  %(prog)s "http://example.com" --no-explanation
        """
    )
    
    parser.add_argument(
        'url',
        nargs='?',
        help='URL to analyze'
    )
    
    parser.add_argument(
        '--batch',
        metavar='FILE',
        help='File containing URLs (one per line)'
    )
    
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Run in interactive mode'
    )
    
    parser.add_argument(
        '--no-explanation',
        action='store_true',
        help='Skip SHAP explanation (faster)'
    )
    
    parser.add_argument(
        '--model',
        default=None,
        help='Path to model file (default: models/phishing_model.pkl)'
    )
    
    args = parser.parse_args()
    
    # Determine model path
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = Path(__file__).parent.parent / 'models' / 'phishing_model.pkl'
    
    # Check if model exists
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("\nPlease train the model first:")
        print("  python model/train.py")
        sys.exit(1)
    
    # Initialize CLI
    try:
        cli = PhishGuardCLI(str(model_path))
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Execute based on arguments
    if args.interactive:
        cli.interactive_mode()
    
    elif args.batch:
        # Read URLs from file
        try:
            with open(args.batch, 'r') as f:
                urls = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            print(f"Error: File not found: {args.batch}")
            sys.exit(1)
        
        # Batch predict
        results = cli.batch_predict(urls)
        cli.display_batch_results(results)
    
    elif args.url:
        # Single URL prediction
        result = cli.predict_url(args.url, show_explanation=not args.no_explanation)
        cli.display_result(result)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()