# PhishGuard - Setup and Deployment Guide

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

## 🚀 Installation

### 1. Clone/Download the Project

```bash
cd phishing_detection
```

### 2. Create Virtual Environment

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 📊 Download Dataset

### Option 1: Manual Download
1. Visit https://www.kaggle.com/datasets/hassaanmustafavi/phishing-urls-dataset
2. Download the dataset
3. Extract and place `phishing_urls.csv` in the `data/` directory

### Option 2: Kaggle API
```bash
# Configure Kaggle API (first time only)
# 1. Create account on kaggle.com
# 2. Go to Account settings > API > Create New API Token
# 3. This downloads kaggle.json
# 4. Place it in ~/.kaggle/ (Linux/Mac) or C:\Users\<user>\.kaggle\ (Windows)

# Download dataset
kaggle datasets download -d hassaanmustafavi/phishing-urls-dataset
unzip phishing-urls-dataset.zip -d data/
```

## 🎓 Training the Model

### Full Training Pipeline

```bash
python model/train.py
```

This will:
- Load and preprocess the dataset
- Extract 30+ features from URLs
- Perform 5-fold stratified cross-validation
- Run Optuna hyperparameter optimization (50 trials, ~10-15 minutes)
- Train the final model
- Evaluate on test set
- Save model to `models/phishing_model.pkl`
- Generate evaluation plots in `results/`

### Expected Output

```
Model saved to: models/phishing_model.pkl

Results:
- Accuracy: ~95%+
- Precision: ~94%+
- Recall: ~95%+
- F1 Score: ~94%+
- ROC AUC: ~98%+
```

### Customization

Edit `model/train.py` to adjust:
- `n_trials`: Number of Optuna trials (default: 50)
- `test_size`: Train/test split ratio (default: 0.2)
- Feature engineering parameters

## 🖥️ Using the CLI

### Single URL Prediction

```bash
python cli/phishguard.py "http://suspicious-site.com/login"
```

### Batch Prediction

Create a file with URLs (one per line):
```bash
# urls.txt
http://example.com
http://phishing-site.com/secure/login
http://legitimate-bank.com
```

Run batch prediction:
```bash
python cli/phishguard.py --batch urls.txt
```

### Interactive Mode

```bash
python cli/phishguard.py --interactive
```

### CLI Options

```bash
python cli/phishguard.py --help

Options:
  --batch FILE           File with URLs (one per line)
  --interactive, -i      Run in interactive mode
  --no-explanation       Skip SHAP explanation (faster)
  --model PATH          Custom model path
```

## 🌐 Running the API

### Start the Server

```bash
# Development mode (auto-reload)
uvicorn api.app:app --reload

# Production mode
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### Access the API

- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **API Root**: http://localhost:8000/

### API Examples

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Predict Single URL:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "url": "http://suspicious-login.com/verify",
    "include_explanation": true
  }'
```

**Batch Prediction:**
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "urls": [
      "http://example.com",
      "http://phishing-site.com"
    ],
    "include_explanation": false
  }'
```

**Python Client Example:**
```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "url": "http://suspicious-site.com/login",
        "include_explanation": True
    }
)

result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Probability: {result['probability']:.2%}")
```

## 📝 Exploratory Data Analysis

### Run Jupyter Notebook

```bash
# Install Jupyter if not already installed
pip install jupyter

# Start Jupyter
cd notebooks
jupyter notebook eda.ipynb
```

The notebook includes:
- Dataset overview and statistics
- Class distribution analysis
- Feature extraction and comparison
- Correlation analysis
- Visualization of key patterns

## 🔧 Troubleshooting

### Model Not Found Error

```bash
Error: Model not found at models/phishing_model.pkl
```

**Solution:** Train the model first:
```bash
python model/train.py
```

### Import Errors

```bash
ModuleNotFoundError: No module named 'lightgbm'
```

**Solution:** Install all dependencies:
```bash
pip install -r requirements.txt
```

### Memory Issues During Training

**Solution:** Reduce dataset size or Optuna trials:
```python
# In model/train.py
trainer.tune_hyperparameters(X_train, y_train, n_trials=20)  # Reduce from 50
```

### API Port Already in Use

**Solution:** Use a different port:
```bash
uvicorn api.app:app --port 8001
```

## 🚀 Production Deployment

### Docker Deployment (Recommended)

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t phishguard .
docker run -p 8000:8000 phishguard
```

### Cloud Deployment

**AWS EC2:**
1. Launch Ubuntu instance
2. Install Python and dependencies
3. Clone/upload project
4. Train model or upload pre-trained model
5. Run with systemd or supervisor

**Google Cloud Run:**
```bash
gcloud run deploy phishguard \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

**Heroku:**
```bash
# Create Procfile
echo "web: uvicorn api.app:app --host 0.0.0.0 --port \$PORT" > Procfile

heroku create phishguard-api
git push heroku main
```

### Performance Optimization

1. **Model Serialization**: Use `pickle` protocol 5 for faster loading
2. **Caching**: Cache feature extraction for repeated URLs
3. **Load Balancing**: Use Nginx or HAProxy for multiple workers
4. **Monitoring**: Add logging and metrics (Prometheus, Grafana)

### Security Best Practices

1. **Rate Limiting**: Implement rate limiting on API endpoints
2. **Input Validation**: Already implemented via Pydantic
3. **HTTPS**: Use SSL/TLS certificates in production
4. **Authentication**: Add API keys or OAuth for production
5. **CORS**: Restrict allowed origins in production

## 📈 Monitoring and Maintenance

### Retraining Schedule

Retrain the model periodically with new phishing URLs:
```bash
# Monthly cron job
0 0 1 * * /path/to/venv/bin/python /path/to/model/train.py
```

### Performance Monitoring

Track these metrics:
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Prediction latency
- API uptime

### Model Versioning

```bash
# Save models with version numbers
models/
  phishing_model_v1.0.pkl
  phishing_model_v1.1.pkl
  phishing_model_v2.0.pkl
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Make changes and test
4. Commit: `git commit -am 'Add feature'`
5. Push: `git push origin feature-name`
6. Create Pull Request

## 📄 License

MIT License - see LICENSE file

## 📧 Support

For issues or questions:
- Check troubleshooting section
- Review API documentation at `/docs`
- Open an issue on GitHub

---

**Note**: This is a machine learning model and may not catch all phishing URLs. Always use multiple layers of security and user education in production environments.