import os
import pandas as pd
import sqlite3

base_dir = os.path.dirname(__file__)
data_dir = os.path.join(base_dir, "..", "data", "steam.csv")
df = pd.read_csv(data_dir)

conn = sqlite3.connect("games.db")
df.to_sql("games", conn, if_exists='replace', index=False)

query = """
    select average_playtime
    from games
    where name = "The Legend of Heroes: Trails in the Sky"
"""
result = pd.read_sql_query(query, conn)
print("Среднее время игры", result/60)