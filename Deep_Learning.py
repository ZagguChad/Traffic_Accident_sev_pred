#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

df = pd.read_csv("cleaned_dataset.csv")

df.head()


# In[2]:


df.shape


# In[3]:


X = df.drop(columns=["Target"])
y = df["Target"]


# In[4]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)


# In[8]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[9]:


import numpy as np

X_train_dl = np.array(X_train_scaled)
X_test_dl = np.array(X_test_scaled)

y_train_dl = np.array(y_train)
y_test_dl = np.array(y_test)


# In[13]:


X_train_cnn = X_train_dl.reshape(X_train_dl.shape[0], X_train_dl.shape[1], 1)
X_test_cnn = X_test_dl.reshape(X_test_dl.shape[0], X_test_dl.shape[1], 1)

X_train_cnn.shape


# In[15]:


get_ipython().system('pip install tensorflow')


# In[16]:


import tensorflow as tf
print(tf.__version__)


# In[17]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout


# In[18]:


cnn = Sequential([
    Conv1D(filters=32, kernel_size=2, activation='relu', input_shape=(12,1)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

cnn.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

cnn.summary()


# In[19]:


print(X_train_cnn.shape)
print(y_train_dl.shape)


# In[21]:


history = cnn.fit(
    X_train_cnn,
    y_train_dl,
    epochs=15,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)


# In[22]:


y_pred_prob = cnn.predict(X_test_cnn)
y_pred = (y_pred_prob > 0.5).astype(int)


# In[25]:


from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

cm = confusion_matrix(y_test_dl, y_pred)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test_dl, y_pred)
precision = precision_score(y_test_dl, y_pred)
recall = recall_score(y_test_dl, y_pred)

TPR = TP/(TP+FN)
TNR = TN/(TN+FP)

print("CNN Results")
print("Accuracy:", round(accuracy,4))
print("Precision:", round(precision,4))
print("Recall:", round(recall,4))
print("TNR:", round(TNR,4))
print("Confusion Matrix:\n", cm)


# In[28]:


from tensorflow.keras.layers import LSTM
cnn_lstm = Sequential([
    Conv1D(filters=32, kernel_size=2, activation='relu', input_shape=(12,1)),
    LSTM(32),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

cnn_lstm.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

cnn_lstm.summary()


# In[29]:


history_lstm = cnn_lstm.fit(
    X_train_cnn,
    y_train_dl,
    epochs=15,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)


# In[30]:


y_pred_prob_lstm = cnn_lstm.predict(X_test_cnn)
y_pred_lstm = (y_pred_prob_lstm > 0.5).astype(int)


# In[31]:


from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

cm = confusion_matrix(y_test_dl, y_pred_lstm)
TN, FP, FN, TP = cm.ravel()

accuracy = accuracy_score(y_test_dl, y_pred_lstm)
precision = precision_score(y_test_dl, y_pred_lstm)
recall = recall_score(y_test_dl, y_pred_lstm)

TPR = TP/(TP+FN)
TNR = TN/(TN+FP)

print("CNN-LSTM Results")
print("Accuracy:", round(accuracy,4))
print("Precision:", round(precision,4))
print("Recall:", round(recall,4))
print("TNR:", round(TNR,4))
print("Confusion Matrix:\n", cm)


# In[ ]:




