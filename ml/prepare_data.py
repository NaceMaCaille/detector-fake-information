import pandas as pd
import random
import stanza
import re

# 1. Налаштування Stanza
print("Завантаження моделі Stanza (uk)...")
stanza.download('uk')
nlp = stanza.Pipeline('uk', processors='tokenize,lemma,pos')

def clean_and_lemmatize(text):
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = text.lower().strip()
    doc = nlp(text)
    lemmas = [word.lemma for sent in doc.sentences for word in sent.words 
              if word.upos in ['NOUN', 'VERB', 'ADJ', 'ADV']]
    return " ".join(lemmas)

# 2. Генератор тематичних даних (ВИПРАВЛЕНИЙ)
def generate_balanced_data(total_records=1000):
    data = []
    
    templates = [
        # ПОЛІТИКА
        {
            "true": "Україна є офіційним кандидатом на вступ до {org}.",
            "fake": "Україна є офіційним членом конфедерації {org_f}.",
            "p": {"org": ["Європейського Союзу"], "org_f": ["Південної Америки", "Центральної Африки"]}
        },
        {
            "true": "Виконавчу владу в Україні здійснює {body}.",
            "fake": "Виконавчу владу в Україні здійснює {body_f}.",
            "p": {"body": ["Кабінет Міністрів"], "body_f": ["Гільдія ковалів", "Рада магістрів"]}
        },
        # МЕДИЦИНА
        {
            "true": "Нормальна температура тіла здорової людини становить приблизно {val} градусів.",
            "fake": "Нормальна температура тіла здорової людини становить приблизно {val_f} градусів.",
            "p": {"val": [36.6], "val_f": [15.5, 55.0, 10.0]}
        },
        {
            "true": "Серце людини складається з {val} камер для перекачування крові.",
            "fake": "Серце людини складається з {val_f} камер для перекачування крові.",
            "p": {"val": ["чотирьох"], "val_f": ["дванадцяти", "сорока", "однієї"]}
        },
        # ЕКОНОМІКА
        {
            "true": "Офіційною грошовою одиницею в Україні є {curr}.",
            "fake": "Офіційною грошовою одиницею в Україні є {curr_f}.",
            "p": {"curr": ["гривня"], "curr_f": ["золотий дукат", "британський фунт", "крипто-монета"]}
        },
        {
            "true": "Податок на додану вартість в Україні нараховується за ставкою {val} відсотків.",
            "fake": "Податок на додану вартість в Україні нараховується за ставкою {val_f} відсотків.",
            "p": {"val": [20], "val_f": [95, 0.1, 500]}
        },
        # НАУКА
        {
            "true": "Планета Земля обертається навколо {obj} за один рік.",
            "fake": "Планета Земля обертається навколо {obj_f} за один рік.",
            "p": {"obj": ["Сонця"], "obj_f": ["Місяця", "Полярної зірки", "Марса"]}
        },
        {
            "true": "Формула води в хімії позначається як {form}.",
            "fake": "Формула води в хімії позначається як {form_f}.",
            "p": {"form": ["H2O"], "form_f": ["C2H5OH", "NaCl", "Au10"]}
        },
        # ПОБУТ
        {
            "true": "Для приготування яєчні необхідно використовувати {item}.",
            "fake": "Для приготування яєчні необхідно використовувати {item_f}.",
            "p": {"item": ["курячі яйця"], "item_f": ["річковий пісок", "пластикові гранули"]}
        },
        {
            "true": "Побутові холодильники призначені для {task} продуктів.",
            "fake": "Побутові холодильники призначені для {task_f} продуктів.",
            "p": {"task": ["охолодження та зберігання"], "task_f": ["випікання", "прасування", "висушування"]}
        }
    ]

    count_per_class = total_records // 2
    
    for _ in range(count_per_class):
        temp = random.choice(templates)
        
        # Істина
        t_text = temp["true"]
        for k, v in temp["p"].items():
            if f"{{{k}}}" in t_text: t_text = t_text.replace(f"{{{k}}}", str(random.choice(v)))
        data.append({"text": t_text, "label": 1})
        
        # Фейк
        f_text = temp["fake"]
        for k, v in temp["p"].items():
            if f"{{{k}}}" in f_text: f_text = f_text.replace(f"{{{k}}}", str(random.choice(v)))
        data.append({"text": f_text, "label": 0})
        
    return data

# 3. Виконання
print("Генерація 1000 текстів...")
raw_data = generate_balanced_data(1000)
df = pd.DataFrame(raw_data).sample(frac=1).reset_index(drop=True)

print("Лематизація...")
df['processed_text'] = df['text'].apply(clean_and_lemmatize)

# Збереження
df.to_csv('balanced_factual_dataset.csv', index=False, encoding='utf-8-sig')

print("\n--- Готово! ---")
print(df.head())