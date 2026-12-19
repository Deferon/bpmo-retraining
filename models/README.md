# Хранение моделей

PyCaret создаёт файл `/state/models/best_model.pkl` в томе Docker. MLflow хранит отдельные версии со всеми этапами преобразования в `/state/artifacts`. Их можно скачать из интерфейса MLflow после запуска. Для переноса файла победителя на компьютер выполните из корня проекта команду `docker compose cp router:/state/models/best_model.pkl ./models/best_model.pkl`. В Git бинарные объекты Python не включены.
