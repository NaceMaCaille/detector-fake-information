from django.urls import path
from web import views

app_name = 'web'

urlpatterns = [
    path('', views.get_main, name='index'),
    path('/check/', views.check_news, name='check_news'),
]