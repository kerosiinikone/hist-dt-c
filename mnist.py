from sklearn.datasets import fetch_openml
import numpy as np

LIMIT=1000

mnist = fetch_openml('mnist_784', version=1)
image = mnist.data.to_numpy()
X, y = image, mnist['target']

y_label=(y==5)

X[:LIMIT].reshape(1, -1).astype(np.float32).tofile('features.mat')
y_label[:LIMIT].to_numpy().reshape(1, -1).astype(np.float32).tofile('labels.mat')

print(X[0, 0])


