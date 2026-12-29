"""
Unit tests for URL feature extraction
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from features.url_features import URLFeatureExtractor


class TestURLFeatureExtractor:
    """Test suite for URL feature extraction."""
    
    @pytest.fixture
    def extractor(self):
        """Create a feature extractor instance."""
        return URLFeatureExtractor()
    
    def test_extractor_initialization(self, extractor):
        """Test that extractor initializes correctly."""
        assert extractor is not None
        assert len(extractor.SUSPICIOUS_KEYWORDS) > 0
        assert len(extractor.URL_SHORTENERS) > 0
    
    def test_basic_url_extraction(self, extractor):
        """Test basic feature extraction on a simple URL."""
        url = "http://example.com"
        features = extractor.extract_features(url)
        
        assert isinstance(features, dict)
        assert len(features) > 0
        assert 'url_length' in features
        assert 'domain_length' in features
        assert 'is_https' in features
    
    def test_https_detection(self, extractor):
        """Test HTTPS detection."""
        url_https = "https://example.com"
        url_http = "http://example.com"
        
        features_https = extractor.extract_features(url_https)
        features_http = extractor.extract_features(url_http)
        
        assert features_https['is_https'] == 1
        assert features_http['is_https'] == 0
    
    def test_url_length_features(self, extractor):
        """Test URL length calculations."""
        url = "http://example.com/path/to/page"
        features = extractor.extract_features(url)
        
        assert features['url_length'] == len(url)
        assert features['domain_length'] > 0
        assert features['path_length'] > 0
    
    def test_character_counting(self, extractor):
        """Test character counting features."""
        url = "http://sub1.sub2.example.com/path?key=value&other=123"
        features = extractor.extract_features(url)
        
        assert features['num_dots'] == url.count('.')
        assert features['num_slashes'] == url.count('/')
        assert features['num_questionmarks'] == url.count('?')
        assert features['num_equals'] == url.count('=')
        assert features['num_ampersands'] == url.count('&')
    
    def test_suspicious_keyword_detection(self, extractor):
        """Test suspicious keyword detection."""
        url_suspicious = "http://example.com/login/verify/account"
        url_normal = "http://example.com/about"
        
        features_suspicious = extractor.extract_features(url_suspicious)
        features_normal = extractor.extract_features(url_normal)
        
        assert features_suspicious['has_suspicious_keyword'] == 1
        assert features_suspicious['num_suspicious_keywords'] > 0
        assert features_normal['num_suspicious_keywords'] == 0
    
    def test_ip_address_detection(self, extractor):
        """Test IP address in URL detection."""
        url_ip = "http://192.168.1.1/admin"
        url_domain = "http://example.com"
        
        features_ip = extractor.extract_features(url_ip)
        features_domain = extractor.extract_features(url_domain)
        
        assert features_ip['has_ip_address'] == 1
        assert features_domain['has_ip_address'] == 0
    
    def test_url_shortener_detection(self, extractor):
        """Test URL shortener detection."""
        url_shortener = "http://bit.ly/abc123"
        url_normal = "http://example.com"
        
        features_shortener = extractor.extract_features(url_shortener)
        features_normal = extractor.extract_features(url_normal)
        
        assert features_shortener['is_url_shortener'] == 1
        assert features_normal['is_url_shortener'] == 0
    
    def test_subdomain_counting(self, extractor):
        """Test subdomain counting."""
        url_multi_subdomain = "http://sub1.sub2.sub3.example.com"
        url_single_subdomain = "http://www.example.com"
        url_no_subdomain = "http://example.com"
        
        features_multi = extractor.extract_features(url_multi_subdomain)
        features_single = extractor.extract_features(url_single_subdomain)
        features_none = extractor.extract_features(url_no_subdomain)
        
        assert features_multi['num_subdomains'] > features_single['num_subdomains']
        assert features_single['has_subdomain'] == 1
    
    def test_path_depth(self, extractor):
        """Test path depth calculation."""
        url_deep = "http://example.com/level1/level2/level3/page"
        url_shallow = "http://example.com/page"
        url_root = "http://example.com"
        
        features_deep = extractor.extract_features(url_deep)
        features_shallow = extractor.extract_features(url_shallow)
        features_root = extractor.extract_features(url_root)
        
        assert features_deep['path_depth'] > features_shallow['path_depth']
        assert features_shallow['path_depth'] > features_root['path_depth']
    
    def test_query_parameters(self, extractor):
        """Test query parameter extraction."""
        url_with_query = "http://example.com?key1=val1&key2=val2&key3=val3"
        url_without_query = "http://example.com"
        
        features_with = extractor.extract_features(url_with_query)
        features_without = extractor.extract_features(url_without_query)
        
        assert features_with['has_query'] == 1
        assert features_with['num_query_params'] == 3
        assert features_without['has_query'] == 0
        assert features_without['num_query_params'] == 0
    
    def test_entropy_calculation(self, extractor):
        """Test entropy calculation."""
        # Random string should have higher entropy than repeated characters
        random_text = "aB3xK9pQz"
        repeated_text = "aaaaa"
        
        entropy_random = extractor._calculate_entropy(random_text)
        entropy_repeated = extractor._calculate_entropy(repeated_text)
        
        assert entropy_random > entropy_repeated
        assert entropy_repeated >= 0
    
    def test_empty_url(self, extractor):
        """Test handling of empty URL."""
        features = extractor.extract_features("")
        
        assert isinstance(features, dict)
        assert all(val == 0 for val in features.values())
    
    def test_invalid_url(self, extractor):
        """Test handling of invalid URL."""
        features = extractor.extract_features(None)
        
        assert isinstance(features, dict)
        assert all(val == 0 for val in features.values())
    
    def test_feature_count_consistency(self, extractor):
        """Test that all URLs produce same number of features."""
        urls = [
            "http://example.com",
            "https://sub.example.com/path?query=1",
            "http://192.168.1.1",
            ""
        ]
        
        feature_counts = [len(extractor.extract_features(url)) for url in urls]
        
        assert len(set(feature_counts)) == 1  # All should be the same
    
    def test_get_feature_names(self, extractor):
        """Test getting feature names."""
        feature_names = extractor.get_feature_names()
        
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert 'url_length' in feature_names
    
    def test_feature_value_types(self, extractor):
        """Test that all feature values are numeric."""
        url = "http://example.com/path?key=value"
        features = extractor.extract_features(url)
        
        for key, value in features.items():
            assert isinstance(value, (int, float, np.integer, np.floating)), \
                f"Feature {key} has non-numeric value: {value} ({type(value)})"
    
    def test_suspicious_extension_detection(self, extractor):
        """Test suspicious file extension detection."""
        url_suspicious = "http://example.com/download.exe"
        url_normal = "http://example.com/page.html"
        
        features_suspicious = extractor.extract_features(url_suspicious)
        features_normal = extractor.extract_features(url_normal)
        
        assert features_suspicious['has_suspicious_extension'] == 1
        assert features_normal['has_suspicious_extension'] == 0


def test_extract_features_from_dataframe():
    """Test batch feature extraction from DataFrame."""
    import pandas as pd
    from features.url_features import extract_features_from_dataframe
    
    # Create sample DataFrame
    df = pd.DataFrame({
        'url': [
            'http://example.com',
            'https://sub.example.org/path',
            'http://192.168.1.1'
        ]
    })
    
    # Extract features
    features_df = extract_features_from_dataframe(df)
    
    assert len(features_df) == len(df)
    assert len(features_df.columns) > 0
    assert not features_df.isnull().any().any()


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])