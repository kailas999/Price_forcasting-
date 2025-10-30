from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.views import View
import json
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import joblib
import os
from datetime import datetime

# Create your views here.
@method_decorator(csrf_exempt, name='dispatch')
class ForecastingView(View):
    def get(self, request):
        return render(request, 'forecasting.html')
    
    def post(self, request):
        try:
            # Parse JSON data from request
            data = json.loads(request.body)
            date_str = data.get('date')
            
            if not date_str:
                return JsonResponse({'error': 'Date is required'}, status=400)
            
            # Convert date string to datetime
            target_date = datetime.strptime(date_str, '%Y-%m-%d')
            
            # For demonstration, we'll retrain the model each time
            # In production, you would use a pre-trained model
            df = pd.read_csv('backend/dataset/price_series_clean.csv')
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            df.sort_index(inplace=True)
            
            # Train the model
            model = ExponentialSmoothing(
                df['avg_monthly_price'],
                trend='add',
                seasonal='add',
                seasonal_periods=12
            ).fit()
            
            # Calculate the number of months to forecast
            last_date = df.index[-1]
            # Access year and month attributes directly from pandas Timestamp
            months_diff = (target_date.year - last_date.year) * 12 + (target_date.month - last_date.month)
            
            if months_diff <= 0:
                return JsonResponse({'error': 'Date must be in the future'}, status=400)
            
            # Generate forecast
            forecast = model.forecast(months_diff)
            predicted_price = forecast.iloc[-1]  # Get the prediction for the target date
            
            return JsonResponse({
                'date': date_str,
                'predicted_price': float(predicted_price),
                'message': 'Forecast generated successfully'
            })
            
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)