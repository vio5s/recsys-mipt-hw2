# ДЗ 2

ФИО: Чучурюкина Виктория Геннадьевна

Датасет: Дзен, оценки юзеров статьям и тексты статей

Ссылка на архив: https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0

Подготовка данных:
- при первом запуске ноутбук сам скачивает архив (~760 МБ) в data/ и распаковывает его
- если не скачалось, то архив можно скачать руками по ссылке и распаковать в data/, должны получиться файлы data/zen_dataset/user_ratings.gz и data/zen_dataset/item_meta.gz

Запуск из папки hw2:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace experiments.ipynb
```
