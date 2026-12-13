import os
from huggingface_hub import hf_hub_download

# Создаем папку dataset, если её нет
os.makedirs("dataset", exist_ok=True)


print("Скачивание embeddings.parquet...")
hf_hub_download(
    repo_id="yandex/yambda", 
    filename="embeddings.parquet", 
    repo_type="dataset", 
    local_dir="dataset"
)

print("Готово! Файлы лежат в папке dataset/")