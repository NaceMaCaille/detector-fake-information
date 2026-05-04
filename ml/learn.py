from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import pandas as pd
import os
import numpy as np

base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, 'training_dataset.csv')

# Завантаження даних
df = pd.read_csv(file_path)

if 'processed_text' not in df.columns:
    raise ValueError(
        f"Помилка! У файлі {file_path} відсутня колонка 'processed_text'. "
        f"Доступні колонки: {list(df.columns)}"
    )

X = df['processed_text']
y = df['label']  # 1 - правда, 0 - фейк

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

stop_words_ukr = [
    'і', 'в', 'на', 'що', 'як', 'це', 'був', 'за', 'до', 'у', 'та', 'з', 'а', 'по',
    'день', 'знайти', 'мати', 'свій', 'той', 'який', 'про', 'він', 'вона', 'вони',
    'бути', 'могти', 'сказати', 'один', 'цей', 'такий', 'тільки', 'ще'
]

# Модель
model = Pipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=7000,
        min_df=3,
        sublinear_tf = True,
        stop_words=None,
    )),
    ('classifier', LogisticRegression(
        C=0.5,
        solver='liblinear',
        class_weight='balanced'
    ))
])

# Навчання
model.fit(X_train, y_train)

# ===== ОЦІНКА МОДЕЛІ =====
probs = model.predict_proba(X_test)[:, 1]

threshold = 0.4  # спробуй 0.35–0.45
y_pred = (probs > threshold).astype(int)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=["Фейк", "Правда"]))

print("\n=== Confusion Matrix ===")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# (опційно — більш читабельно)
print("\nРозшифровка:")
print(f"TN (правильно фейк): {cm[0][0]}")
print(f"FP (фейк як правда): {cm[0][1]}")
print(f"FN (правда як фейк): {cm[1][0]}")
print(f"TP (правильно правда): {cm[1][1]}")

# ===== ТЕСТОВИЙ ПРИКЛАД =====
test_sample = ["Це офіційна заява уряду України"]
prob = model.predict_proba(test_sample)[0][1]
pred = int(prob > threshold)
print(f"\nТест: {model.predict(test_sample)}")
print(f"Ймовірність: {model.predict_proba(test_sample)}")

# ===== ЗБЕРЕЖЕННЯ =====
joblib.dump(model, 'fake_news_model.pkl')
print("\nМодель успішно збережена!")

# ===== АНАЛІЗ СЛІВ =====
vocab = model.named_steps['tfidf'].get_feature_names_out()
weights = model.named_steps['classifier'].coef_[0]

word_weights = pd.DataFrame({'word': vocab, 'weight': weights})

print("\nТОП-10 маркерів ФЕЙКУ:")
print(word_weights.sort_values(by='weight').head(10))