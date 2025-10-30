# Price Forecasting Project

This project forecasts average monthly prices for the next 12 months using historical data and provides a Django web application for real-time forecasting.

## Project Structure

```
.
├── backend/
│   ├── dataset/
│   │   ├── price_data.csv          # Original dataset
│   │   └── price_series_clean.csv  # Cleaned dataset
│   ├── forecasting_analysis.py     # Main analysis script
│   ├── forecasting_model.pkl       # Trained forecasting model
│   ├── price_forecast_next12.csv   # Forecast results
│   └── *.png                       # Visualization plots
├── forecasting_api/                # Django app for forecasting
│   ├── templates/
│   │   └── forecasting.html        # Frontend interface
│   ├── urls.py                     # App URL configuration
│   └── views.py                    # API endpoints
├── price_forecasting_django/       # Django project settings
├── price_forecasting_analysis.ipynb# Jupyter notebook documentation
├── manage.py                       # Django management script
├── django_env/                     # Virtual environment (Python packages)
└── README.md                       # This file
```

## Dataset

- File: `backend/dataset/price_data.csv`
- Period: January 2005 - September 2025 (249 months)
- Columns:
  - `date`: Monthly timestamps
  - `avg_monthly_price`: Recorded monthly prices

## Getting Started

### Prerequisites

- Python 3.8+
- Django 5.2+
- Required Python packages (see requirements.txt)

### Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv django_env
   ```
3. Activate the virtual environment:
   ```bash
   # On Windows
   django_env\Scripts\activate
   
   # On macOS/Linux
   source django_env/bin/activate
   ```
4. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Analysis

To run the complete forecasting analysis:
```bash
python backend/forecasting_analysis.py
```

This will:
- Clean and preprocess the data
- Perform exploratory data analysis
- Train and evaluate forecasting models
- Generate 12-month forecasts
- Create visualization plots

### Running the Django Application

1. Run database migrations:
   ```bash
   python manage.py migrate
   ```

2. Start the development server:
   ```bash
   python manage.py runserver
   ```

3. Access the application at `http://127.0.0.1:8000/`

## Methodology

### Data Preprocessing

- Converted date column to proper datetime format
- Set frequency to monthly (MS)
- Filled missing values using time-based interpolation
- Detected and treated outliers using IQR capping

### Exploratory Data Analysis

- Visualized overall price trend over time
- Decomposed time series to identify trend and seasonality (period = 12 months)

### Model Development

Compared three forecasting approaches:

1. **Naive Forecast**: Last value repeated
2. **Seasonal Naive Forecast**: Same month last year
3. **Holt-Winters Exponential Smoothing**: Additive trend and seasonality with 12-month period

### Model Evaluation

Used the last 12 months (2024-2025) as test set with metrics:
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

## Results

The forecasting results are saved in `backend/price_forecast_next12.csv`.

Sample forecast for next 12 months:
| Date       | Forecasted Price |
|------------|------------------|
| 2025-10-01 | 14,472.17        |
| 2025-11-01 | 14,487.78        |
| 2025-12-01 | 14,560.12        |
| 2026-01-01 | 14,450.44        |
| 2026-02-01 | 14,672.22        |
| 2026-03-01 | 14,857.75        |
| 2026-04-01 | 14,654.38        |
| 2026-05-01 | 15,061.61        |
| 2026-06-01 | 14,835.38        |
| 2026-07-01 | 14,843.58        |
| 2026-08-01 | 14,944.19        |
| 2026-09-01 | 15,118.00        |

## Business Insights

Based on the forecasted price trends:

1. **Price Increase Forecast**: Plan inventory and logistics to manage higher costs
2. **Price Decrease Forecast**: Increase marketing or exports to utilize excess supply
3. **Stable Prices**: Maintain production and investment strategy

To measure effectiveness:
1. Track actual vs predicted prices over time
2. Monitor impact on sales, revenue, and inventory costs

## Django Integration

The Django web application provides:

1. **API Endpoint**: `/predict/` accepts a date and returns forecasted price
2. **Frontend Interface**: HTML/JS form for user interaction
3. **Model Deployment**: Pre-trained model loaded from pickle file

### API Usage

To get a price prediction for a specific date, send a POST request to `/predict/`:

```bash
curl -X POST http://127.0.0.1:8000/predict/ \
  -H "Content-Type: application/json" \
  -d '{"date": "2026-05-01"}'
```

Response:
```json
{
  "date": "2026-05-01",
  "predicted_price": 15061.609804676298,
  "message": "Forecast generated successfully"
}
```

## Monitoring and Maintenance

- Log prediction requests and model errors
- Schedule periodic retraining to address model drift
- Set up alerts for significant deviations between actual and predicted values

## Deliverables

1. Cleaned dataset: `backend/dataset/price_series_clean.csv`
2. Forecasted output: `backend/price_forecast_next12.csv`
3. Jupyter Notebook: `price_forecasting_analysis.ipynb`
4. Visualization plots: `price_trend.png`, `decomposition_plot.png`, `forecast_plot.png`
5. Trained model: `backend/forecasting_model.pkl`
6. Django web application for real-time forecasting
7. Requirements file: `requirements.txt`