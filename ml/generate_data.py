import pandas as pd
import random

# Бази слів для генерації
fake_triggers = ["Шок", "Терміново", "Сенсація", "Увага", "Інсайд", "Таємниця"]
fake_subjects = ["вчені", "анонімні джерела", "колишні агенти", "хакери", "очевидці"]
fake_actions = ["приховують", "виявили", "зламали", "засекретили", "розкрили"]
fake_objects = ["план захоплення світу", "істину про 5G", "метод лікування раку", "справжній курс валют", "змову масонів"]
fake_calls = ["не видаляйте це", "поширте негайно", "перейдіть за посиланням", "це знищать"]

real_subjects = ["Верховна Рада", "Національний банк", "Кабінет Міністрів", "Пресслужба президента", "Укравтодор"]
real_actions = ["ухвалила", "оприлюднила", "затвердила", "повідомила про", "розпочала"]
real_objects = ["новий бюджет", "законопроєкт про освіту", "звіт про інфляцію", "ремонт доріг", "стратегію безпеки"]
real_details = ["на засіданні у вівторок", "згідно з офіційними даними", "у межах програми реформ", "на замовлення ЄС"]

data = []

# Генеруємо 250 фейків
for _ in range(250):
    text = f"{random.choice(fake_triggers)}! {random.choice(fake_subjects)} {random.choice(fake_actions)} {random.choice(fake_objects)}: {random.choice(fake_calls)}."
    data.append({"text": text, "label": 0})

# Генеруємо 250 правдивих новин
for _ in range(250):
    text = f"{random.choice(real_subjects)} {random.choice(real_actions)} {random.choice(real_objects)} {random.choice(real_details)}."
    data.append({"text": text, "label": 1})

df = pd.DataFrame(data)
df.to_csv('dataset_500.csv', index=False, encoding='utf-8-sig')
print("Файл 'dataset_500.csv' успішно створено!")