import numpy as np
import pandas as pd

df = pd.read_csv("./data/sonar.all-data")

# permute randomly
df = df.sample(frac=1)

# set the label to 1 if "R", else 0
X, y = df.iloc[:, :-1], df.iloc[:, -1]

y_label=(y=="R")

X.to_numpy().reshape(1, -1).astype(np.float32).tofile('features.mat')
y_label.to_numpy().reshape(1, -1).astype(np.float32).tofile('labels.mat')
