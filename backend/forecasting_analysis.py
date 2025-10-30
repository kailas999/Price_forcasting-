import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(file_path):
    """Load and preprocess the price data"""
    # Load data
    df = pd.read_csv(file_path)
    
    # Convert date column to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Set date as index
    df.set_index('date', inplace=True)
    
    # Sort by date
    df.sort_index(inplace=True)
    
    # Set frequency to monthly
    df = df.asfreq('MS')
    
    # Check for missing values
    if df.isnull().sum().sum() > 0:
        # Fill missing values using interpolation
        df['avg_monthly_price'] = df['avg_monthly_price'].interpolate(method='time')
    
    # Save cleaned data
    df.to_csv('backend/dataset/price_series_clean.csv')
    
    return df

def detect_and_treat_outliers(df):
    """Detect and treat outliers using IQR method"""
    # Calculate Q1, Q3, and IQR
    Q1 = df['avg_monthly_price'].quantile(0.25)
    Q3 = df['avg_monthly_price'].quantile(0.75)
    IQR = Q3 - Q1
    
    # Define outlier bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap outliers
    df['avg_monthly_price'] = np.where(df['avg_monthly_price'] > upper_bound, upper_bound, df['avg_monthly_price'])
    df['avg_monthly_price'] = np.where(df['avg_monthly_price'] < lower_bound, lower_bound, df['avg_monthly_price'])
    
    return df

def perform_eda(df):
    """Perform exploratory data analysis"""
    # Plot the time series
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['avg_monthly_price'])
    plt.title('Average Monthly Price Over Time')
    plt.xlabel('Date')
    plt.ylabel('Average Monthly Price')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('backend/price_trend.png')
    plt.close()
    
    # Decompose the time series
    decomposition = seasonal_decompose(df['avg_monthly_price'], model='additive', period=12)
    
    # Plot decomposition
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    decomposition.observed.plot(ax=axes[0])
    axes[0].set_title('Original')
    decomposition.trend.plot(ax=axes[1])
    axes[1].set_title('Trend')
    decomposition.seasonal.plot(ax=axes[2])
    axes[2].set_title('Seasonal')
    decomposition.resid.plot(ax=axes[3])
    axes[3].set_title('Residual')
    plt.tight_layout()
    plt.savefig('backend/decomposition_plot.png')
    plt.close()

def train_baseline_models(train_data, test_data):
    """Train and evaluate baseline models"""
    # Naive forecast (last value repeated)
    naive_forecast = [train_data[-1]] * len(test_data)
    
    # Seasonal naive forecast (same month last year)
    seasonal_naive_forecast = train_data[-12:].tolist()  # Last 12 months
    
    return naive_forecast, seasonal_naive_forecast

def train_holt_winters(train_data):
    """Train Holt-Winters exponential smoothing model"""
    # Fit Holt-Winters model with additive trend and seasonality
    model = ExponentialSmoothing(
        train_data,
        trend='add',
        seasonal='add',
        seasonal_periods=12
    ).fit()
    
    return model

def evaluate_model(actual, predicted, model_name):
    """Evaluate model performance"""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
    print(f"{model_name} Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")
    print("-" * 30)
    
    return mae, rmse, mape

def generate_forecast(model, steps):
    """Generate forecast for specified number of steps"""
    forecast = model.forecast(steps)
    return forecast

def plot_forecast_results(df, test_data, predictions_dict, forecast):
    """Plot actual vs predicted and forecast"""
    plt.figure(figsize=(12, 6))
    
    # Plot historical data
    plt.plot(df.index, df['avg_monthly_price'], label='Historical Data')
    
    # Plot test data
    plt.plot(test_data.index, test_data.values, label='Actual Test Data', marker='o')
    
    # Plot model predictions
    for model_name, predictions in predictions_dict.items():
        plt.plot(test_data.index, predictions, label=f'{model_name} Predictions', marker='x')
    
    # Plot forecast
    forecast_dates = pd.date_range(start=df.index[-1] + pd.DateOffset(months=1), periods=len(forecast), freq='MS')
    plt.plot(forecast_dates, forecast, label='Forecast', marker='s', linestyle='--')
    
    plt.title('Actual vs Predicted and Forecast')
    plt.xlabel('Date')
    plt.ylabel('Average Monthly Price')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('backend/forecast_plot.png')
    plt.close()

def main():
    """Main function to run the complete analysis"""
    # Load and preprocess data
    print("Loading and preprocessing data...")
    df = load_and_preprocess_data('backend/dataset/price_data.csv')
    
    # Detect and treat outliers
    print("Detecting and treating outliers...")
    df = detect_and_treat_outliers(df)
    
    # Perform EDA
    print("Performing exploratory data analysis...")
    perform_eda(df)
    
    # Split data into train and test sets (use last 12 months as test set)
    train_data = df['avg_monthly_price'][:-12]
    test_data = df['avg_monthly_price'][-12:]
    
    # Train baseline models
    print("Training baseline models...")
    naive_forecast, seasonal_naive_forecast = train_baseline_models(train_data, test_data)
    
    # Train Holt-Winters model
    print("Training Holt-Winters model...")
    hw_model = train_holt_winters(train_data)
    
    # Make predictions on test set
    hw_predictions = hw_model.forecast(len(test_data))
    
    # Evaluate models
    print("\nModel Evaluation:")
    print("=" * 30)
    evaluate_model(test_data.values, naive_forecast, "Naive")
    evaluate_model(test_data.values, seasonal_naive_forecast, "Seasonal Naive")
    evaluate_model(test_data.values, hw_predictions, "Holt-Winters")
    
    # Generate 12-month forecast
    print("Generating 12-month forecast...")
    forecast = generate_forecast(hw_model, 12)
    
    # Create forecast dataframe
    forecast_dates = pd.date_range(start=df.index[-1] + pd.DateOffset(months=1), periods=12, freq='MS')
    forecast_df = pd.DataFrame({
        'date': forecast_dates,
        'forecasted_price': forecast.values
    })
    
    # Save forecast to CSV
    forecast_df.to_csv('backend/price_forecast_next12.csv', index=False)
    
    # Plot results
    predictions_dict = {
        'Naive': naive_forecast,
        'Seasonal Naive': seasonal_naive_forecast,
        'Holt-Winters': hw_predictions
    }
    plot_forecast_results(df, test_data, predictions_dict, forecast)
    
    print("\nAnalysis complete!")
    print("Outputs saved:")
    print("- Cleaned data: backend/dataset/price_series_clean.csv")
    print("- Price trend plot: backend/price_trend.png")
    print("- Decomposition plot: backend/decomposition_plot.png")
    print("- Forecast plot: backend/forecast_plot.png")
    print("- Forecast results: backend/price_forecast_next12.csv")

if __name__ == "__main__":
    main()