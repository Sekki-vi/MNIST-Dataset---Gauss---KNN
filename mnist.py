# imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from scipy.stats import multivariate_normal as nvm

# Parsing the data
df_test = pd.read_csv('PATH_to_test')
df_train = pd.read_csv('PATH_to_train')

X_test = df_test.to_numpy()
X_train = df_train.to_numpy()

y_test = X_test[:,2]
y_train = X_train[:,2]

X_test = X_test[:,3:]
X_train = X_train[:,3:]

scaler = MinMaxScaler(feature_range=(0, 1))

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

"""# Data Visualization"""

def show_me(X):
  plt.imshow(X.reshape(28, 28), cmap='hot')

show_me(X_test[408])

def show_me_all_mean(X, y):
  fig, axes = plt.subplots(2, 5, figsize=(12, 5))
  for k, ax in enumerate(axes.flat):
    plt.sca(ax)
    show_me(sum(X[y==k,:]/len(X[y==k,:])))
    ax.set_title(f"{k}")
    ax.axis('off')

  plt.tight_layout()
  plt.show()

show_me_all_mean(X_test, y_test)

"""# Naive Bayes Classifier

"""

class GaussNB():

  def fit(self, X, y, epsilon = 1.1e-2):

    self.likelihoods = dict()
    self.priors = dict()

    self.K = set(y.astype(int))

    for k in self.K:

      X_k = X[y == k]
      self.likelihoods[k]={"mean": X_k.mean(axis=0), "cov": X_k.var(axis=0) + epsilon}
      self.priors[k] = len(X_k)/len(X)

  def predict(self, X):
    N, D = X.shape
    P_hat = np.zeros((N, len(self.K)))

    for k, l in self.likelihoods.items():
      P_hat[:,k] = nvm.logpdf(X, l["mean"], l["cov"]) + np.log(self.priors[k])

    return P_hat.argmax(axis=1)

gnb = GaussNB()

gnb.fit(X_train_scaled, y_train)

def compare_test_to_likelihood_gnb(k):
  train_mean = gnb.likelihoods[k]['mean'].reshape(28, 28)
  test_mean = X_test_scaled[y_test == k].mean(axis=0).reshape(28, 28)
  difference_abs = np.abs(test_mean - train_mean)
  difference = test_mean - train_mean

  threshold = 0.01
  mask = (train_mean > threshold) | (test_mean > threshold)
  filtered_diff = difference_abs[mask]
  mad = np.mean(filtered_diff)
  mse = np.mean(difference[mask] ** 2)

  plt.figure(figsize=(12, 4))

  plt.subplot(1, 3, 1)
  plt.imshow(test_mean, cmap="hot")
  plt.title(f"Test mean for {k}")
  plt.axis("off")

  plt.subplot(1, 3, 2)
  plt.imshow(train_mean, cmap="hot")
  plt.title(f"Learned mean for {k}")
  plt.axis("off")

  plt.subplot(1, 3, 3)
  plt.imshow(difference_abs, cmap="hot", vmax=0.3)
  plt.title("Difference")
  plt.axis("off")

  plt.tight_layout()
  plt.show()

  print("Mean absolute difference (Zeros omitted): {:.2f}%".format(mad * 100))
  print("Max difference: {:.2f}%".format(np.max(difference_abs) * 100))
  print("MSE: {:.2f}%".format(mse * 100))

for k in range(len(gnb.likelihoods)):
  compare_test_to_likelihood_gnb(k)

def accuracy(y_train, y_hat):
  return np.mean(y_train==y_hat)

y_hat_NB = gnb.predict(X_test_scaled)

accuracy(y_test, y_hat_NB)

def label_accuracy(y_test, predicted):
  for label in range(10):
    mask = (y_test == label)
    acc = np.mean(y_test[mask] == predicted[mask])
    print(f"Accuracy at label {label}: {acc*100:.2f}%")

label_accuracy(y_test, y_hat_NB)

plt.figure(figsize=(10,7))
y_actu = pd.Series(y_test, name='Actual')
y_pred = pd.Series(y_hat_NB, name='Predicted')
cm = pd.crosstab(y_actu, y_pred)
ax = sns.heatmap(cm, annot=True, fmt="d")
plt.ylabel('True label')
plt.xlabel('Predicted label')

def wrong_predict(idx):
  wrong_idx = np.where((y_test == idx) & (y_hat_NB != idx))[0]
  for j in range(10):
    i = wrong_idx[j]
    plt.figure(figsize=(3,3))
    plt.imshow(X_test_scaled[i].reshape(28,28), cmap="hot")
    plt.title(f"True: {y_test[i]} Predicted: {y_hat_NB[i]}")
    plt.axis("off")
  plt.tight_layout()
  plt.show()

wrong_predict(9)

"""#Non - Naive Bayes Classifier"""

class GaussBayes():

  def fit(self, X, y, epsilon=1.1e-2):

    self.likelihoods = dict()
    self.priors = dict()
    self.K = set(y.astype(int))

    for k in self.K:
      X_k = X[y==k,:]
      N_k, D = X_k.shape
      mu_k = X_k.mean(axis=0)
      self.likelihoods[k] = {"mean": mu_k,
                             "cov": (1/N_k) * np.matmul((X_k - mu_k).T, X_k-mu_k) + epsilon * np.identity(D)
                             }
      self.priors[k] = len(X_k) / len(X)

  def predict(self, X):
    N, D = X.shape
    P_hat = np.zeros((N, len(self.K)))

    for k, l in self.likelihoods.items():
      P_hat[:,k] = nvm.logpdf(X, l['mean'], l['cov']) + np.log(self.priors[k])

    return P_hat.argmax(axis=1)

gaussb = GaussBayes()

gaussb.fit(X_train_scaled, y_train)

y_hat_NNB = gaussb.predict(X_test_scaled)

accuracy(y_test, y_hat_NNB)

label_accuracy(y_test, y_hat_NNB)

plt.figure(figsize=(10,7))
y_actu = pd.Series(y_test, name='Actual')
y_pred = pd.Series(y_hat_NNB, name='Predicted')
cm = pd.crosstab(y_actu, y_pred)
ax = sns.heatmap(cm, annot=True, fmt="d")
plt.ylabel('True label')
plt.xlabel('Predicted label')

wrong_predict(9)

"""# K-Nearest Neighbors"""

class KNNClassifier():
  def fit(self, X, y):
    self.X = X
    self.y = y

  def predict(self, X, K, epsilon=1e-3):
    N = len(X)
    y_hat = np.zeros(N)

    for i in range(N):
      dist2 = np.sum((self.X - X[i])**2, axis=1)
      idxt = np.argsort(dist2)[:K]
      gamma_k = 1/(np.sqrt(dist2[idxt] + epsilon))
      y_hat[i] = np.bincount(self.y[idxt], weights=gamma_k).argmax()

    return y_hat

knn_instance = KNNClassifier()

knn_instance.fit(X_train_scaled, y_train)

y_hat_KNN = knn_instance.predict(X_test_scaled, K=3)

accuracy(y_test, y_hat_KNN)

plt.figure(figsize=(10,7))
y_actu = pd.Series(y_test, name='Actual')
y_pred = pd.Series(y_hat_KNN, name='Predicted')
cm = pd.crosstab(y_actu, y_pred)
ax = sns.heatmap(cm, annot=True, fmt="d")
plt.ylabel('True label')
plt.xlabel('Predicted label')