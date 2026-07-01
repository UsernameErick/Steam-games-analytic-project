import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

base_dir = os.path.dirname(__file__) # поиск файла по абсолютному пути для надежности 
dataset_path = os.path.join(base_dir, "../data", "steam.csv")
df = pd.read_csv(dataset_path)

# print(df.head())
# print(df.info())
# print(df.isnull().sum())

df['total_ratings'] = df['positive_ratings'] + df['negative_ratings']
df['positive_ratio'] = df['positive_ratings']/df['total_ratings']

top_owner_games = df.sort_values(by='owners', ascending=False)
print("Top games by owners:\n", top_owner_games[['name', 'owners', 'price']].head(10))

df = df[df['total_ratings'] > 1000] # топ-игр по рейтингу. чтобы не попались игры с 3 отзывами и 100% положительных

top_rated = df.sort_values(by='positive_ratio', ascending=False)
print("\nTop rated ever:\n", top_rated[['name', 'positive_ratio', 'total_ratings']].head(10))

# price analytics
plt.figure(figsize=(10, 6))
plt.scatter(df['price'], df['positive_ratio']) # распределение по цене и положительным оценкам
plt.xlabel("Price")
plt.ylabel("Positive Ratio")
plt.title("Price & Rating")
plt.show()

# correlation of price and positive ratio
correlation = df['price'].corr(df['positive_ratio']) # зависимость
print("Correlation =", correlation) # 1 - сильная положительная связь, 0 - связи нет, -1 - сильная отрицательная связь. (1 - дорогая игра всегда оценивается хорошо)

# genre analytics
df['genres'] = df['genres'].str.split(';') # теперь жанры будут идти как отдельные строки через запятую, а не "Action;Indie;Shooter"
# explode
genres_df = df.explode('genres') # было CS - Action, Shooter, стало CS - Action, CS - Shooter

genre_counts = (genres_df['genres'].value_counts()) # value_counts считает сколько раз встретились значения, сортирует по убыванию
print("The most common genre on Steam:\n", genre_counts.head(10)) # каких жанров больше всего в стим

genre_rating = (genres_df.groupby('genres')['positive_ratio'].mean().sort_values(ascending=False))
print("Best genres by positive reviews(AVG):\n", genre_rating.head(10))

# visualization
genre_rating.head(10).plot(kind="bar", figsize=(10, 8))
plt.title("Best genres")
plt.ylabel("AVG Rating of Games")
plt.rc('axes', labelsize=10)
plt.xticks(rotation = 45)
plt.show()

# developer / publisher analysis
top_frequent_developers = (df['developer'].value_counts()) # самые часто встречающиеся разрабы, кто выпускает больше всего игр
print("The most frequent Developers:\n", top_frequent_developers.head(10))

dev_count = (df['developer'].value_counts()) # список разрабов и их кол-во раз в качестве автора(кол-во игр, короче). по убыванию

valid_devs = dev_count[dev_count>=5].index # отфильтровали разрабов, у которых меньше 5 продуктов. чтобы разраб с 1 игрой и 100% рейтинга не выиграл
filtered_devs = df[df['developer'].isin(valid_devs)] # добавляем в датафрейм filtered_devs только тех, кто есть в valid_devs(с 5+ играми)
best_devs = (filtered_devs.groupby('developer')['positive_ratio'].mean().sort_values(ascending=False)) # сортируем девелоперов по средней положительной оценке по убыванию
print("Top rated developers:\n", best_devs.head(10))

best_devs.head(10).plot(kind="bar", figsize=(10, 8))
plt.title("Top rated developers")
plt.ylabel("Positive Rating")
plt.xticks(rotation=45)
plt.show()

# top games by playtime

playtime_df = df[df['total_ratings']>1000] # отфильтровываем все мусорные непопулярные игры по кол-ву ревью
df['average_playtime'] = df['average_playtime']/60 # из минут в часы

top_playtime_games = (playtime_df.sort_values(by='average_playtime', ascending=False))
print("Top games by Play Time\n", top_playtime_games[['name', 'average_playtime']].head(10))

# correlation playtime vs rating
corr_playtime_rating = df['average_playtime'].corr(df['positive_ratio']) # игры, в которые много играют, хорошо оцениваются?
print("Playtime vs Rating: ", corr_playtime_rating)

plt.figure(figsize=(10, 6))
plt.scatter(df['average_playtime'], df['positive_ratio'])
plt.xlabel("AVG Playtime")
plt.ylabel("Positive ratio")
plt.title("AVG Time vs Positive Ratio")
plt.show()

# owners range fix (100000-200000 теперь будут 150000(avg))
def clean_owners(owner_range):
    low, high = owner_range.split('-')
    low = int(low)
    high = int(high)
    avg = (low+high)/2
    return avg

df['owners_avg'] = df['owners'].apply(clean_owners) # применяем. теперь диапазон купивших игру не строка из промежутка а 1 число

corr_owners_rating = df['owners_avg'].corr(df['positive_ratio']) # много купивших = успех?
print("Owners count vs Positive Ratio", corr_owners_rating)

corr_owners_playtime = df['owners_avg'].corr(df['average_playtime'])
print("Owners count vs Their playtime", corr_owners_playtime)

corr_owners_price = df['owners_avg'].corr(df['price'])
print("Owners count vs Price of the game", corr_owners_price)

# simple ML prediction
median_owners = df['owners_avg'].median()

df['success'] = (df['owners_avg'] > median_owners).astype(int) # сравнение записывало в success True/False, после astype(int) там 1/0. соответственно, в classification_report в конце будут классы 1 и 0

features = ['price', 'positive_ratio', 'average_playtime', 'total_ratings'] # просто признаки

X = df[features] # данные об игре
y = df['success'] # hit/flop (успех/провал)

X_train, X_test, y_train, y_test = (train_test_split(X, y, test_size=0.2, random_state=42))
model = LogisticRegression()
model.fit(X_train, y_train) # тренируем модель по приблизительным данным. модель ищет закономерность между features и success игра или нет
prediction = model.predict(X_test)

print("Successful games classification_report:\n", classification_report(y_test, prediction))

# feature importance (какие признаки модель посчитала самыми важными для success)
importance = pd.DataFrame({'feature': features, 'importance': model.coef_[0]}) # model.coef_ - это веса признака. будет так: price - вес, positive_ratio - вес, avg_playtime - вес, total_ratings - вес.
print(importance.sort_values(by='importance', ascending=False)) # сортировка от самых больших признаков-весов до самых маленьких

# т.к. признаки довольно разные(price 0-60, а avg_playtime может быть и тысячи часов), то можно сделать scaling, чтобы  примерно привести все к одному масштабу
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train) # обучение scaler на X_train
X_test_scaled = scaler.transform(X_test) # не fit_ потому что test должен сам без ответов думать. fit всегда изучает данные, чтобы обучиться, поэтому для X_test всегда transform!

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

importance = pd.DataFrame({'feature': features, 'importance':model.coef_[0]})
print(importance.sort_values(by='importance', ascending=False))
# после получения предикта по взвешенным данным мы делаем вывод, что на успех игры сильно влияет ее общий рейтинг(pos+neg обзоры), немножко среднее время нахождения в ней, слабо соотношение полож. обзоров, и заметно отрицательно влияет высокая цена.
# т.к. total_ratings и positive_ratio связаны, поэтому positive_ratio кажется менее значительным, а веса на себя перетянуло больше total_ratings
# плюс много total_ratings это напрямую много owners(на что и опирается модель при решении success или нет(owners_avg)). если много обзоров, значит и много купивших, и наоборот. это подсказка для модели

# visualization
corr_matrix = df[['price', 'positive_ratio', 'average_playtime', 'total_ratings', 'owners_avg']].corr()
plt.figure(figsize=(10, 6))
sns.heatmap(corr_matrix, annot=True)
plt.title("Correlation Heatmap")
plt.show() # какие признаки и насколько сильно связаны

# feature importance
importance = importance.sort_values(by='importance', ascending=False)
importance.plot(x='feature', y='importance', kind='bar', figsize=(10, 6))
plt.title("Feature Importance")
plt.show()

# для сравнения результатов я хочу испытать другую модель - Random Forest. Она думает как древо, постоянно комбинируя признаки и пытаясь понять, что влияет на успех и какая комба лучшая
# например average_playtime для РПГ-игр влияет сильнее, но LogisticRegression это не поймет, потому что у нее глобальный importance для всех сразу, в то время как RandomForest
# знает что в комбинации с другими признаками(average_playtime + rpg) это имеет большое влияние(или например наоборот плохое влияние будет у indie + высокий price)
rf_model = RandomForestClassifier(random_state=42)

# обучение
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

print("RandomForest classification_report", classification_report(y_test, rf_predictions))

rf_importance = pd.DataFrame({'feature': features, 'importance': rf_model.feature_importances_}) # у RandomForest есть встроенный importance

print(rf_importance.sort_values(by='importance', ascending=False))
# получив новые выводы, можно так же увидеть, что total_ratings все равно имеет решающий "голос", но стоит учитывать, что importance у этих моделей не сравниваемы.
# у LogisticRegression показана прямая либо обратная зависимость с помощью знаков +/-, в то время как у RandomForest лишь +, обозначающий влияние на решение дерева.