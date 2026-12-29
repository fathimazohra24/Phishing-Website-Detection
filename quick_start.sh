cd phishing_detection
./quick_start.sh  # Automated setup
python model/train.py  # Train model (10-15 min)
python cli/phishguard.py "http://example.com"  # Test CLI
uvicorn api.app:app --reload  # Start API