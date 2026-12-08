# Справочник pandas

Функции и выражения, которые использовались в проекте, сгруппированы по задачам. Пример — из `notebooks/01_eda.ipynb` или этапа 0. Версия: pandas 3.0. Справочник пополняется на каждом этапе: новый приём — новая строка.

Обозначения: `df` — DataFrame, `s` — Series, `y = train["deal_probability"]`.

## 1. Загрузка и первый взгляд

| Что | Код | Заметка |
|---|---|---|
| Размер | `train.shape` | `(строки, колонки)`; без скобок — это атрибут |
| Первые строки | `train.head(3)` | |
| Типы колонок | `train.dtypes` | В pandas 3 строки — `str` на Arrow, а не `object` |
| Описательная статистика | `y.describe()` | count, mean, std, min, перцентили, max |
| Число уникальных | `train["description"].nunique()` | NaN не считается |
| Память | `train.memory_usage(deep=True)` | Без `deep=True` строки посчитаются неверно |
| Сменить тип на категорию | `train["region"].astype("category")` | Коды int8 до 127 категорий; окупается при малом числе уникальных |
| Минимум и максимум даты-строки | `train["activation_date"].min()` | Работает только для ISO `YYYY-MM-DD` |

## 2. Выбор строк и колонок

| Что | Код | Заметка |
|---|---|---|
| Одна колонка | `train["price"]` | Series |
| Булева маска | `mask = train["price"].isna()` | Series из True/False |
| Строки по маске, одна колонка | `train.loc[mask, "deal_probability"]` | `.loc[строки, колонки]` |
| Инверсия маски | `train.loc[~mask, ...]` | `~` — «не»; `not` для Series не работает |
| Условие на значение | `train.loc[train["parent_category_name"] == "Услуги", "price"]` | |
| Несколько условий | `df[(a > 0) & (b == "x")]` | `&`, `\|` и скобки вокруг каждого условия |
| Фильтр Series по самой себе | `missing[missing > 0]` | |
| Колонки по условию | `train.columns[train.isna().mean() > 0]` | Индекс колонок с пропусками |

## 3. Доли, счёт, пропуски

| Что | Код | Заметка |
|---|---|---|
| Доля по условию | `(y == 0).mean()` | Среднее булевой маски = доля True |
| То же длиннее | `(y == 0).sum() / y.shape[0]` | Эквивалентно |
| Доля пропусков по колонкам | `train.isna().mean()` | Series: колонка → доля |
| Число пропусков | `s.isna().sum()` | |
| Размер | `s.size`, `len(s)` | `size` считает и NaN, `count()` — нет |
| Частоты значений | `s.value_counts()` | По убыванию, NaN не считается |
| Доли значений | `s.value_counts(normalize=True)` | Сумма = 1 |
| Частые ненулевые значения | `y[y > 0].round(3).value_counts().head(10)` | Проверка дискретности |
| Пропуски в одних строках | `(a.isna() == b.isna()).all()` | Точная проверка, а не сравнение округлённых долей |

## 4. Сортировка и округление

| Что | Код | Заметка |
|---|---|---|
| Сортировка Series | `missing.sort_values(ascending=False)` | Возвращает новый объект |
| Сортировка таблицы по колонке | `na_effect.sort_values("diff", ascending=False)` | |
| По модулю | `df.sort_values("diff", key=abs, ascending=False)` | Крупные разницы любого знака вверху |
| Топ-N | `df.nlargest(5, "ratio")` | Короче `sort_values().head()` |
| Округление для показа | `missing.round(3)` | Только для показа, не для сравнений |

## 5. Группировка

| Что | Код | Заметка |
|---|---|---|
| Среднее по группам | `train.groupby("parent_category_name")["deal_probability"].mean()` | |
| Размер групп | `.groupby(...).size()` | |
| Стандартная ошибка по группам | `.groupby(...)["deal_probability"].sem()` | `sem = std / √n`, std с `ddof=1` |
| Несколько агрегатов с именами | см. ниже | Named aggregation: `имя=(колонка, функция)` |
| Своя функция в агрегате | `("price", lambda s: s.isna().mean())` | Доля пропусков внутри группы |
| Две группировки сразу | `.groupby(["parent_category_name", "price_na"])` | Индекс из двух уровней (MultiIndex) |
| Второй уровень индекса → колонки | `.unstack()` | Колонки `False` и `True` |
| Временная колонка без изменения df | `train.assign(price_na=train["price"].isna())` | Возвращает копию |

```python
g = train.groupby("parent_category_name").agg(
    n=("deal_probability", "size"),
    share_na_price=("price", lambda s: s.isna().mean()),
    target_mean=("deal_probability", "mean"),
)
```

```python
within = (
    train.assign(price_na=train["price"].isna())
    .groupby(["parent_category_name", "price_na"])["deal_probability"]
    .mean()
    .unstack()
)
within["diff"] = within[True] - within[False]
within["n_na"] = train[train["price"].isna()].groupby("parent_category_name").size()
```

## 6. Сборка таблиц

| Что | Код | Заметка |
|---|---|---|
| Таблица из списка словарей | `pd.DataFrame(rows)` | Каждый словарь — строка |
| Таблица из словаря Series | `pd.DataFrame({"a": s1, "b": s2})` | Строки выравниваются по индексу |
| Новая колонка из других | `comp["ratio"] = comp["share_na"] / comp["share_all"]` | Поэлементно, по индексу |
| Заменить NaN | `s.fillna(0)` | |

```python
comp = pd.DataFrame({
    "share_na": train.loc[train["image"].isna(), "parent_category_name"].value_counts(normalize=True),
    "share_all": train["parent_category_name"].value_counts(normalize=True),
    "mean_target": train.groupby("parent_category_name")["deal_probability"].mean(),
})
comp["contrib"] = (comp["share_na"] - comp["share_all"]) * (comp["mean_target"] - y.mean())
```

## 7. Графики (matplotlib)

```python
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(y, bins=50)
ax.set_xlabel("deal_probability")
ax.set_yscale("log")   # пик в нуле не задавит остальное
plt.show()
```

Один интерфейс на график: если создан `ax`, то `ax.hist`, `ax.set_xlabel`, а не `plt.xlabel`.

## 8. Ловушки

| Ловушка | Как выглядит | Как правильно |
|---|---|---|
| Результат не сохранён | `missing.sort_values(...)` в середине ячейки ничего не меняет | `missing = missing.sort_values(...)` или показать последней строкой ячейки |
| Сортировка по знаковой разнице | Большие отрицательные разницы внизу, их не видно | `key=abs` |
| Сравнение округлённых чисел | 0,075 = 0,075 после `round(3)`, а точные доли могут различаться | Сравнивать точно или через `.all()` |
| Выравнивание по индексу | В `pd.DataFrame({...})` категория, которой нет в одной Series, получит NaN | Проверить `isna().sum()`, при необходимости `fillna(0)` |
| `and` / `or` с Series | `ValueError: truth value of a Series is ambiguous` | `&`, `\|`, `~` и скобки |
| `size` против `count` | `size` считает NaN, `count` — нет | Выбирать осознанно |
| `sem()` и `std()` | По умолчанию `ddof=1` (выборочная), у NumPy `np.std` — `ddof=0` | Не смешивать |
| Смешение `plt` и `ax` | Подписи уходят не на тот график | Один интерфейс |
| Строки в pandas 3 | Подсказки про `object` из pandas 2 устарели | Тип `str` на Arrow |
