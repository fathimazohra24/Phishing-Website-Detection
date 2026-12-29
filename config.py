"""
PhishGuard Configuration

Central configuration for paths, parameters, and settings.
"""

from pathlib import Path

# ============================================================================
# Paths
# ============================================================================

# Project root
PROJECT_ROOT = Path(__file__).parent

# Data
DATA_DIR = PROJECT_ROOT / 'data'
DATASET_PATH = DATA_DIR / 'phishing_urls.csv'

# Models
MODELS_DIR = PROJECT_ROOT / 'models'
MODEL_PATH = MODELS_DIR / 'phishing_model.pkl'

# Results
RESULTS_DIR = PROJECT_ROOT / 'results'

# Notebooks
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR, NOTEBOOKS_DIR]:
    directory.mkdir(exist_ok=True)


# ============================================================================
# Model Training Configuration
# ============================================================================

TRAINING_CONFIG = {
    # Data split
    'test_size': 0.2,
    'random_state': 42,
    
    # Cross-validation
    'cv_folds': 5,
    
    # Hyperparameter tuning
    'n_trials': 5,
    'optuna_timeout': None,  # seconds, None for no timeout
    
    # Early stopping
    'early_stopping_rounds': 100,
    
    # Logging
    'log_evaluation_period': 100,
}


# ============================================================================
# Feature Engineering Configuration
# ============================================================================

FEATURE_CONFIG = {
    # Suspicious keywords to check in URLs
    'suspicious_keywords': [
        'login', 'signin', 'account', 'update', 'verify', 'secure',
        'bank', 'paypal', 'amazon', 'ebay', 'password', 'confirm',
        'suspended', 'locked', 'unusual', 'click', 'billing', 'wallet'
    ],
    
    # URL shortener domains
    'url_shorteners': [
        'bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 't.co',
        'is.gd', 'buff.ly', 'adf.ly'
    ],
    
    # Common legitimate TLDs
    'common_tlds': ['com', 'org', 'net', 'edu', 'gov'],
    
    # Suspicious file extensions
    'suspicious_extensions': ['.exe', '.zip', '.rar', '.apk', '.dmg']
}


# ============================================================================
# API Configuration
# ============================================================================

API_CONFIG = {
    'title': 'PhishGuard API',
    'version': '1.0.0',
    'description': 'ML-based phishing URL detection with explainable AI',
    
    # CORS
    'allow_origins': ['*'],  # Restrict in production
    'allow_credentials': False,
    'allow_methods': ['*'],
    'allow_headers': ['*'],
    
    # Rate limiting (requests per minute)
    'rate_limit': 60,
    
    # Batch prediction limits
    'max_batch_size': 100,
    
    # URL validation
    'max_url_length': 2048,
}


# ============================================================================
# CLI Configuration
# ============================================================================

CLI_CONFIG = {
    # SHAP explanation
    'default_top_features': 10,
    
    # Batch processing
    'show_progress': True,
    
    # Output formatting
    'use_rich': True,  # Use rich library for formatting if available
}


# ============================================================================
# Explainability Configuration
# ============================================================================

EXPLAINABILITY_CONFIG = {
    # SHAP
    'shap_sample_size': 1000,  # For background dataset
    'top_features_display': 10,
    
    # Confidence levels (based on distance from 0.5)
    'confidence_thresholds': {
        'very_high': 0.4,
        'high': 0.3,
        'medium': 0.15,
        'low': 0.0
    }
}


# ============================================================================
# Logging Configuration
# ============================================================================

LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'level': 'INFO',
            'formatter': 'standard',
            'stream': 'ext://sys.stdout'
        },
        'file': {
            'class': 'logging.FileHandler',
            'level': 'DEBUG',
            'formatter': 'standard',
            'filename': str(PROJECT_ROOT / 'phishguard.log'),
            'mode': 'a'
        }
    },
    'loggers': {
        '': {
            'handlers': ['console', 'file'],
            'level': 'INFO',
            'propagate': True
        }
    }
}


# ============================================================================
# Environment-specific overrides
# ============================================================================

def get_config(environment='development'):
    """
    Get configuration for specific environment.
    
    Args:
        environment: 'development', 'testing', or 'production'
        
    Returns:
        Configuration dictionary
    """
    config = {
        'environment': environment,
        'project_root': PROJECT_ROOT,
        'paths': {
            'data': DATA_DIR,
            'models': MODELS_DIR,
            'results': RESULTS_DIR,
        },
        'training': TRAINING_CONFIG,
        'features': FEATURE_CONFIG,
        'api': API_CONFIG,
        'cli': CLI_CONFIG,
        'explainability': EXPLAINABILITY_CONFIG,
    }
    
    # Environment-specific overrides
    if environment == 'production':
        config['api']['allow_origins'] = ['https://yourdomain.com']
        config['api']['rate_limit'] = 100
        config['training']['n_trials'] = 5  # More trials for better model
    
    elif environment == 'testing':
        config['training']['n_trials'] = 2 # Faster testing
        config['training']['cv_folds'] = 2
    
    return config


if __name__ == "__main__":
    # Print configuration
    import json
    config = get_config('development')
    
    print("PhishGuard Configuration (Development)")
    print("=" * 60)
    
    for key, value in config.items():
        if isinstance(value, dict):
            print(f"\n{key.upper()}:")
            for k, v in value.items():
                print(f"  {k}: {v}")
        else:
            print(f"{key}: {value}")