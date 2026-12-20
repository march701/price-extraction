# Avito price-extraction

Модель извлекает максимальную цену, которую покупатель предложил или согласился заплатить. Ответ — фрагмент его реплики в исходном написании или `NONE`.

## Запуск

Проверено на Python 3.11.13, PyTorch 2.7.1+cu128 и RTX 3090. Нужна GPU с CUDA и BF16. Положите исходные `train.csv`, `val.csv` и `test.csv` в `data/`. При первом обучении скрипт скачает указанную ревизию базовой модели с Hugging Face.

```bash
python3 -m pip install -r requirements.txt

HF_HUB_DISABLE_TELEMETRY=1 python3 -B -m src.train_qa \
  --train data/train.csv \
  --model ai-forever/ruRoberta-large \
  --revision 5192d064ca6ac67c14c40e017ce41612e010f05f \
  --services-weight 2 --seed 42 --epochs 6 \
  --output outputs/checkpoint_6epochs

HF_HUB_OFFLINE=1 python3 -B -m src.evaluate_qa \
  --data data/val.csv --checkpoint outputs/checkpoint_6epochs

HF_HUB_OFFLINE=1 python3 -B -m src.predict_qa \
  --data data/test.csv --checkpoint outputs/checkpoint_6epochs \
  --output answer.csv
```

Обучение заняло 11 минут. Скрипт сохраняет эпоху и общий порог, выбранные на внутренней калибровке. В отправленном прогоне выбрана **4-я эпоха из 6**, порог **2,75**. При повторном обучении результат может немного отличаться даже с тем же seed.

Скрипт проверяет заголовок `chat_id,target_price`, уникальность и полноту ID и отсутствие пустых предсказаний. ID читаются как строки, поэтому `007` сохраняется, а поля с запятой экранирует CSV-запись.

## Модель и оценка

RuRoBERTa-large предсказывает начало и конец ответа. При извлечении разрешены фрагменты только одной реплики покупателя. Длинные диалоги разбиваются на окна по 256 токенов с перекрытием 96. Для Services вес обучающих примеров удвоен.

Из `train.csv` выделили 12 722 диалога для обучения, 3 179 для калибровки и 3 975 для контроля. Дубликаты по ID и нормализованному тексту оставляли в одной части. На калибровке выбирали эпоху и порог, на контроле сравнивали модели. Официальный `val` использовали для проверки с уже выбранным порогом.

| Модель | Внутренний Macro-F1 | Официальный Macro-F1 | Stepik Macro-F1 |
|---|---:|---:|---:|
| Regex | 63,82% | — | — |
| CatBoost | 73,03% | — | — |
| RuRoBERTa-large, Services 2×, прогон на 4 эпохи | 86,01% | 87,67% | 88,120% |
| **RuRoBERTa-large, Services 2×, прогон на 6 эпох** | **86,00%** | **88,95%** | **88,374%** |
