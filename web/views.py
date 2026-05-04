from django.shortcuts import render
from django.apps import apps

def get_main(request):
    return render(request, 'web/index.html')

def check_news(request):
    web_config = apps.get_app_config('web')
    model = web_config.model
    
    # Створюємо змінну для результату
    result_text = None 
    
    if request.method == 'POST':
        user_text = request.POST.get('news_text')
        
        if user_text: # Перевіряємо, чи текст не пустий
            prediction = model.predict([user_text])[0]
            
            # Конвертуємо число у текст
            if prediction == 1:
                result_text = "Правда"
            else:
                result_text = "Фейк"
        
    # Передаємо result_text у шаблон через контекст
    return render(request, 'web/index.html', {'result': result_text})