import os
import joblib
from django.apps import AppConfig
from django.conf import settings

class WebConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'web'

    model = None

    def ready(self):
        
        model_path = os.path.join(settings.BASE_DIR, 'fake_news_model.pkl')

        if os.path.exists(model_path):
            WebConfig.model = joblib.load(model_path)
            print("Complete!")
        else:
            print("Error")