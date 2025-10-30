from django.urls import path
from .views import ForecastingView

urlpatterns = [
    path('', ForecastingView.as_view(), name='forecast'),
]