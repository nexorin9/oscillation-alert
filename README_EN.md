# Oscillation Alert

Automatically infer health risks from daily作息 time series and build an作息 feature → risk prediction model.

## Project Introduction

Oscillation Alert is a health risk assessment tool based on time series analysis. It analyzes users' sleep-wake cycles, extracts core features such as morning awakening fluctuations, sleep fragmentation, and circadian rhythm regularity, and uses machine learning models to predict potential health risks (such as stress levels and sleep disorder risks).

## Features

- **Data Collection**: Supports downloading public academic datasets, generating simulated data, and manual CLI input
- **Feature Extraction**: Automatically calculates indicators such as morning awakening fluctuations, sleep fragmentation, and circadian rhythm regularity
- **Risk Prediction**: Uses linear regression and clustering methods to establish an作息 feature → health risk mapping
- **LLM Interpretation**: Integrates OpenAI/Anthropic APIs to convert data analysis results into readable health advice reports
- **Web API**: Provides REST API interface for Web UI calls

## Installation

```bash
cd oscillation-alert
pip install -r requirements.txt
```

## Quick Start (5-minute guide)

### Install Dependencies

```bash
cd oscillation-alert
pip install -r requirements.txt
```

### Running Methods

#### CLI Mode (Command Line)

```bash
# 1. Analyze file data and save report
python cli/main.py --input data/sample.json --output report.txt

# 2. Simulate 7 days作息 data and analyze (default uses linear model)
python cli/main.py --simulate 7

# 3. Manually input JSON data and view detailed logs
echo '{"records": [{"date": "2026-03-10", "sleep_time": "23:30", "wake_time": "07:00"}]}' | python cli/main.py --verbose

# 4. Use clustering model analysis (requires at least 3 samples)
python cli/main.py --simulate 10 --model clustering

# 5. Display version information
python cli/main.py --version
```

#### Web API Mode

```bash
# Start server
python web/app.py

# Access http://localhost:8000 to view Web UI interface
# Access http://localhost:8000/docs to view API documentation (Swagger)

# Test API with curl
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"simulate_days": 7}'
```

#### Web UI Mode

1. Start server: `python web/app.py`
2. Open browser and visit `http://localhost:8000`
3. Select input method in the page:
   - **Upload JSON file**: Select local JSON file
   - **Simulate days data**: Choose 7/14/30 days to generate simulated data
   - **Manual JSON input**: Paste JSON data directly
4. Click "Start Analysis" button to view results
5. Optional: Enter API key in the "API Configuration" section to get LLM interpretation report

Function description:
- **Input Data**: Supports three methods for作息 time data input
- **Feature Extraction**: Automatically calculates morning awakening fluctuations, sleep fragmentation, circadian rhythm indicators
- **Risk Prediction**: Displays risk score (0-10) and level (low/medium/high)
- **Health Advice**: Generates readable health analysis report

## Usage Examples (Detailed)

### CLI Mode - Scenario Demonstration

```bash
# Scenario 1: Analyze sleep abnormal data
python cli/main.py --input test_data/simulated_data_7days.json --output report.txt --model clustering --verbose

# Scenario 2: Quick test default analysis (7 days simulated data)
python cli/main.py --simulate 7 --provider anthropic

# Scenario 3: Batch process multiple files
for f in data/*.json; do
  python cli/main.py --input "$f" --output "reports/$(basename $f .json).txt"
done
```

### Web API Mode - Developer Usage

```bash
# Start server (supports CORS)
python web/app.py

# Access API documentation
open http://localhost:8000/docs

# Use Python to call API
import requests
response = requests.post(
    "http://localhost:8000/analyze",
    json={"simulate_days": 14, "model_type": "linear"}
)
print(response.json())
```

## Project Structure

```
oscillation-alert/
├── data_collector.py      # Data collection module
├── feature_extractor.py   # Feature extraction module
├── models/
│   └── risk_predictor.py  # Risk prediction model
├── interpreter.py         # LLM interpretation module
├── cli/
│   └── main.py            # CLI command line interface
├── web/
│   └── app.py             # Web API application
└── requirements.txt       # Dependency list
```

---

## Support the Author

If you find this project helpful, welcome to support with a donation!

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Currency | Address |
|----------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
