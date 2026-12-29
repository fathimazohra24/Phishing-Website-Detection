"""
URL Feature Engineering Module

Extracts comprehensive features from URLs for phishing detection.
Includes lexical, structural, and behavioral features.
"""
import re
import math
from urllib.parse import urlparse, parse_qs
from typing import Dict, Any
import tldextract
import numpy as np


class URLFeatureExtractor:
    """
    Extracts features from URLs for phishing detection.
    
    Features are designed to capture:
    - Lexical patterns (length, character distribution, entropy)
    - Structural elements (domain, path, query components)
    - Behavioral flags (HTTPS, IP addresses, suspicious patterns)
    """
    
    # Suspicious keywords commonly found in phishing URLs
    SUSPICIOUS_KEYWORDS = [
        'login', 'signin', 'account', 'update', 'verify', 'secure',
        'bank', 'paypal', 'amazon', 'ebay', 'password', 'confirm',
        'suspended', 'locked', 'unusual', 'click', 'billing', 'wallet',
        'credential', 'webscr', 'cgi-bin', 'redirect'
    ]
    
    # Common shortener domains
    URL_SHORTENERS = [
        'bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 't.co',
        'is.gd', 'buff.ly', 'adf.ly', 'shorte.st'
    ]
    
    def __init__(self):
        """Initialize the feature extractor."""
        pass
    
    def extract_features(self, url: str) -> Dict[str, Any]:
        """
        Extract all features from a URL.
        
        Args:
            url: The URL string to analyze
            
        Returns:
            Dictionary of feature name -> feature value
        """
        # Handle edge cases
        if not url or not isinstance(url, str):
            return self._get_empty_features()
        
        url = url.strip()
        
        # Parse URL components
        try:
            parsed = urlparse(url)
            extracted = tldextract.extract(url)
        except Exception:
            return self._get_empty_features()
        
        features = {}
        
        # Lexical features
        features.update(self._extract_lexical_features(url, parsed))
        
        # Structural features
        features.update(self._extract_structural_features(url, parsed, extracted))
        
        # Behavioral features
        features.update(self._extract_behavioral_features(url, parsed, extracted))
        
        return features
    
    def _extract_lexical_features(self, url: str, parsed) -> Dict[str, Any]:
        """Extract lexical/character-based features."""
        features = {}
        
        # Basic lengths
        features['url_length'] = len(url)
        features['domain_length'] = len(parsed.netloc)
        features['path_length'] = len(parsed.path)
        features['query_length'] = len(parsed.query) if parsed.query else 0
        
        # Character counts
        features['num_dots'] = url.count('.')
        features['num_hyphens'] = url.count('-')
        features['num_underscores'] = url.count('_')
        features['num_slashes'] = url.count('/')
        features['num_questionmarks'] = url.count('?')
        features['num_equals'] = url.count('=')
        features['num_ats'] = url.count('@')
        features['num_ampersands'] = url.count('&')
        features['num_hashtags'] = url.count('#')
        features['num_percent'] = url.count('%')
        
        # Digit and letter counts
        features['num_digits'] = sum(c.isdigit() for c in url)
        features['num_letters'] = sum(c.isalpha() for c in url)
        
        # Ratios
        url_len = len(url) if len(url) > 0 else 1  # Avoid division by zero
        features['digit_ratio'] = features['num_digits'] / url_len
        features['letter_ratio'] = features['num_letters'] / url_len
        features['special_char_ratio'] = (url_len - features['num_digits'] - features['num_letters']) / url_len
        
        # Entropy (measure of randomness)
        features['url_entropy'] = self._calculate_entropy(url)
        features['domain_entropy'] = self._calculate_entropy(parsed.netloc)
        
        # Consecutive character patterns
        features['max_consecutive_digits'] = self._max_consecutive_chars(url, str.isdigit)
        features['max_consecutive_letters'] = self._max_consecutive_chars(url, str.isalpha)
        
        return features
    
    def _extract_structural_features(self, url: str, parsed, extracted) -> Dict[str, Any]:
        """Extract structural/component-based features."""
        features = {}
        
        # Domain components
        features['num_subdomains'] = len(extracted.subdomain.split('.')) if extracted.subdomain else 0
        features['has_subdomain'] = 1 if extracted.subdomain else 0
        
        # TLD analysis
        features['tld_length'] = len(extracted.suffix) if extracted.suffix else 0
        features['is_common_tld'] = 1 if extracted.suffix in ['com', 'org', 'net', 'edu', 'gov'] else 0
        
        # Path analysis
        path_parts = [p for p in parsed.path.split('/') if p]
        features['path_depth'] = len(path_parts)
        features['has_path'] = 1 if parsed.path and parsed.path != '/' else 0
        
        # Query parameters
        if parsed.query:
            query_params = parse_qs(parsed.query)
            features['num_query_params'] = len(query_params)
        else:
            features['num_query_params'] = 0
        
        features['has_query'] = 1 if parsed.query else 0
        
        # Fragment
        features['has_fragment'] = 1 if parsed.fragment else 0
        
        # Port
        try:
            features['has_port'] = 1 if parsed.port else 0
        except ValueError:    
            features['has_port'] = 0
        
        return features
    
    def _extract_behavioral_features(self, url: str, parsed, extracted) -> Dict[str, Any]:
        """Extract behavioral/pattern-based features."""
        features = {}
        
        # HTTPS
        features['is_https'] = 1 if parsed.scheme == 'https' else 0
        
        # IP address in URL
        features['has_ip_address'] = 1 if self._contains_ip(parsed.netloc) else 0
        
        # URL shortener
        domain = f"{extracted.domain}.{extracted.suffix}" if extracted.domain and extracted.suffix else ""
        features['is_url_shortener'] = 1 if domain in self.URL_SHORTENERS else 0
        
        # Suspicious keywords
        url_lower = url.lower()
        features['num_suspicious_keywords'] = sum(1 for keyword in self.SUSPICIOUS_KEYWORDS if keyword in url_lower)
        features['has_suspicious_keyword'] = 1 if features['num_suspicious_keywords'] > 0 else 0
        
        # @ symbol (can indicate credential phishing or redirection)
        features['has_at_symbol'] = 1 if '@' in url else 0
        
        # Double slash in path (can indicate redirection)
        features['has_double_slash'] = 1 if '//' in parsed.path else 0
        
        # Prefix/suffix in domain
        features['has_prefix_suffix'] = 1 if '-' in extracted.domain else 0
        
        # Excessive dots in domain
        features['excessive_dots_in_domain'] = 1 if parsed.netloc.count('.') > 3 else 0
        
        # Long domain name (potential typosquatting)
        features['long_domain'] = 1 if len(parsed.netloc) > 30 else 0
        
        # Checking for common file extensions in path
        suspicious_extensions = ['.exe', '.zip', '.rar', '.apk', '.dmg']
        features['has_suspicious_extension'] = 1 if any(ext in url.lower() for ext in suspicious_extensions) else 0
        
        return features
    
    def _calculate_entropy(self, text: str) -> float:
        """
        Calculate Shannon entropy of a string.
        Higher entropy indicates more randomness.
        """
        if not text:
            return 0.0
        
        # Count character frequencies
        prob = [text.count(c) / len(text) for c in set(text)]
        
        # Calculate entropy
        entropy = -sum(p * math.log2(p) for p in prob if p > 0)
        
        return entropy
    
    def _max_consecutive_chars(self, text: str, condition) -> int:
        """Find maximum consecutive characters matching a condition."""
        if not text:
            return 0
        
        max_count = 0
        current_count = 0
        
        for char in text:
            if condition(char):
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count
    
    def _contains_ip(self, netloc: str) -> bool:
        """Check if the netloc contains an IP address."""
        # IPv4 pattern
        ipv4_pattern = r'^(\d{1,3}\.){3}\d{1,3}(:\d+)?$'
        
        # Remove port if present
        host = netloc.split(':')[0]
        
        # Check IPv4
        if re.match(ipv4_pattern, host):
            return True
        
        # Check for hex IP representation
        if re.match(r'^0x[0-9a-fA-F]+$', host):
            return True
        
        return False
    
    def _get_empty_features(self) -> Dict[str, Any]:
        """Return dictionary with all features set to 0 for invalid URLs."""
        feature_names = [
            # Lexical
            'url_length', 'domain_length', 'path_length', 'query_length',
            'num_dots', 'num_hyphens', 'num_underscores', 'num_slashes',
            'num_questionmarks', 'num_equals', 'num_ats', 'num_ampersands',
            'num_hashtags', 'num_percent', 'num_digits', 'num_letters',
            'digit_ratio', 'letter_ratio', 'special_char_ratio',
            'url_entropy', 'domain_entropy',
            'max_consecutive_digits', 'max_consecutive_letters',
            # Structural
            'num_subdomains', 'has_subdomain', 'tld_length', 'is_common_tld',
            'path_depth', 'has_path', 'num_query_params', 'has_query',
            'has_fragment', 'has_port',
            # Behavioral
            'is_https', 'has_ip_address', 'is_url_shortener',
            'num_suspicious_keywords', 'has_suspicious_keyword',
            'has_at_symbol', 'has_double_slash', 'has_prefix_suffix',
            'excessive_dots_in_domain', 'long_domain', 'has_suspicious_extension'
        ]
        
        return {name: 0 for name in feature_names}
    
    def get_feature_names(self) -> list:
        """Get list of all feature names in consistent order."""
        return list(self._get_empty_features().keys())


def extract_features_from_dataframe(df, url_column='url'):
    """
    Extract features from a DataFrame containing URLs.
    
    Args:
        df: pandas DataFrame with URL column
        url_column: name of the column containing URLs
        
    Returns:
        DataFrame with extracted features
    """
    import pandas as pd
    
    extractor = URLFeatureExtractor()
    
    # Extract features for each URL
    features_list = []
    for url in df[url_column]:
        features = extractor.extract_features(url)
        features_list.append(features)
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features_list)
    
    return features_df


if __name__ == "__main__":
    # Example usage
    extractor = URLFeatureExtractor()
    
    # Test URLs
    test_urls = [
        "https://www.google.com",
        "http://suspicious-login-verify.com/account/update",
        "http://192.168.1.1/admin",
        "https://bit.ly/abc123"
    ]
    
    print("Testing URL Feature Extraction:\n")
    for url in test_urls:
        print(f"URL: {url}")
        features = extractor.extract_features(url)
        print(f"  Features extracted: {len(features)}")
        print(f"  Sample features:")
        for key in list(features.keys())[:5]:
            print(f"    {key}: {features[key]}")
        print()