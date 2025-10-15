import pandas as pd
from sklearn.preprocessing import LabelEncoder
from keras.models import Sequential
from keras.layers import Dense

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

df = pd.read_csv("Churn_Modelling.csv")
df = df.drop(columns=["Surname"])

le = LabelEncoder()
df["Geography"] = le.fit_transform(df["Geography"])
df["Gender"] = le.fit_transform(df["Gender"])

print(df.head())

y = df["Exited"]
x = df.drop(columns=["Exited"])

y = y.values.astype("float32")
x = x.values.astype("float32")

model = Sequential()

model.add(Dense(16))
model.add(Dense(32, activation="relu"))
model.add(Dense(32, activation="relu"))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")

model.fit(x, y, epochs=64, batch_size=4)
