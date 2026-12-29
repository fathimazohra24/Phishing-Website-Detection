"""
PhishGuard REST API

FastAPI-based REST API for phishing URL detection with SHAP explanations.
"""

import sys
from pathlib import Path
from typing import List, Optional
import pickle
import numpy as np

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from features.url_features import URLFeatureExtractor
from explain.shap_explainer import PhishingExplainer


# ============================================================================
# Pydantic Models
# ============================================================================

class URLRequest(BaseModel):
    """Request model for single URL prediction."""
    url: str = Field(..., min_length=1, max_length=2048)
    include_explanation: bool = Field(True)
    
    @validator('url')
    def validate_url(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("URL cannot be empty")
        if not any(v.startswith(p) for p in ['http://', 'https://', 'ftp://']):
            v = 'http://' + v
        return v


class BatchURLRequest(BaseModel):
    """Request model for batch predictions."""
    urls: List[str] = Field(..., min_items=1, max_items=100)
    include_explanation: bool = Field(False)
    
    @validator('urls')
    def validate_urls(cls, v):
        validated = []
        for url in v:
            url = url.strip()
            if url:
                if not any(url.startswith(p) for p in ['http://', 'https://', 'ftp://']):
                    url = 'http://' + url
                validated.append(url)
        if not validated:
            raise ValueError("At least one valid URL required")
        return validated


class FeatureContribution(BaseModel):
    """Feature contribution model."""
    feature: str
    value: float
    shap_value: float
    abs_shap_value: float


class Explanation(BaseModel):
    """SHAP explanation model."""
    base_value: float
    top_features: List[FeatureContribution]


class PredictionResponse(BaseModel):
    """Prediction response model."""
    url: str
    prediction: str
    probability: float
    confidence: str
    explanation: Optional[Explanation] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response model."""
    results: List[PredictionResponse]
    summary: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    version: str


# ============================================================================
# Model Manager
# ============================================================================

class ModelManager:
    """Manages ML model and feature extraction."""
    
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.feature_extractor = None
        self.explainer = None
        self.model_loaded = False
        
    def load_model(self, model_path: Path):
        """Load model and initialize components."""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.feature_names = model_data['feature_names']
            self.feature_extractor = URLFeatureExtractor()
            self.explainer = PhishingExplainer(str(model_path))
            self.explainer.initialize_explainer()
            self.model_loaded = True
            
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def predict(self, url: str, include_explanation: bool = True) -> dict:
        """Predict if URL is phishing."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        # Extract features
        features_dict = self.feature_extractor.extract_features(url)
        features = np.array([features_dict[name] for name in self.feature_names])
        features = features.reshape(1, -1)
        
        # Get prediction
        probability = float(self.model.predict(features)[0])
        prediction = "phishing" if probability > 0.5 else "legitimate"
        confidence = self._get_confidence(probability)
        
        result = {
            'url': url,
            'prediction': prediction,
            'probability': probability,
            'confidence': confidence
        }
        
        # Get explanation
        if include_explanation:
            explanation = self.explainer.explain_prediction(features, top_n=10)
            result['explanation'] = {
                'base_value': explanation['base_value'],
                'top_features': explanation['top_features']
            }
        
        return result
    
    def _get_confidence(self, probability: float) -> str:
        """Get confidence level."""
        distance = abs(probability - 0.5)
        if distance >= 0.4:
            return "very high"
        elif distance >= 0.3:
            return "high"
        elif distance >= 0.15:
            return "medium"
        else:
            return "low"


# Initialize model manager
model_manager = ModelManager()


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="PhishGuard API",
    description="ML-based phishing URL detection with explainable AI",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Startup Event
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    model_path = Path(__file__).parent.parent / 'models' / 'phishing_model.pkl'
    
    if not model_path.exists():
        print(f"WARNING: Model not found at {model_path}")
        print("Please train the model first: python model/train.py")
    else:
        model_manager.load_model(model_path)


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Info"])
async def root():
    """API information."""
    return {
        "name": "PhishGuard API",
        "version": "1.0.0",
        "description": "Phishing URL detection with ML and SHAP explanations",
        "endpoints": {
            "GET /": "API information",
            "GET /health": "Health check",
            "POST /predict": "Predict single URL",
            "POST /predict/batch": "Predict multiple URLs"
        },
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health."""
    return HealthResponse(
        status="healthy" if model_manager.model_loaded else "unhealthy",
        model_loaded=model_manager.model_loaded,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_url(request: URLRequest):
    """
    Predict if a URL is phishing.
    
    Args:
        request: URLRequest with url and include_explanation
        
    Returns:
        PredictionResponse with prediction, probability, and explanation
    """
    if not model_manager.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        result = model_manager.predict(
            request.url,
            include_explanation=request.include_explanation
        )
        return PredictionResponse(**result)
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchURLRequest):
    """
    Predict multiple URLs.
    
    Args:
        request: BatchURLRequest with list of urls
        
    Returns:
        BatchPredictionResponse with results for each URL and summary
    """
    if not model_manager.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        results = []
        for url in request.urls:
            try:
                result = model_manager.predict(
                    url,
                    include_explanation=request.include_explanation
                )
                results.append(PredictionResponse(**result))
            except Exception as e:
                # Include error in results
                results.append(PredictionResponse(
                    url=url,
                    prediction="error",
                    probability=0.0,
                    confidence="unknown",
                    explanation=None
                ))
        
        # Create summary
        phishing_count = sum(1 for r in results if r.prediction == "phishing")
        legitimate_count = sum(1 for r in results if r.prediction == "legitimate")
        error_count = sum(1 for r in results if r.prediction == "error")
        
        summary = {
            "total": len(results),
            "phishing": phishing_count,
            "legitimate": legitimate_count,
            "errors": error_count
        }
        
        return BatchPredictionResponse(results=results, summary=summary)
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction error: {str(e)}"
        )


# ============================================================================
# Run Server (for development)
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)