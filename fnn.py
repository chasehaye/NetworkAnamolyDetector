import pandas as pd
import numpy as np

from data_preprocessor import get_processed_data
train_file1 = "./Scene_A/Training-a1-a3.csv"
test_file1 = "./Scene_A/Testing-a2-a4.csv"
train_file2 = "./Scene_B/Training-a1-a2.csv"
test_file2 = "./Scene_B/Testing-a1.csv"
train_file3 = "./Scene_C/Training-a1-a2.csv"
test_file3 = "./Scene_C/Testing-a1-a2-a3.csv"

X_train1, y_train1 = get_processed_data(train_file1, "./cat/", classType='binary')
X_test1, y_test1 = get_processed_data(test_file1, "./cat/", classType='binary')
X_train2, y_train2 = get_processed_data(train_file2, "./cat/", classType='binary')
X_test2, y_test2 = get_processed_data(test_file2, "./cat/", classType='binary')
X_train3, y_train3 = get_processed_data(train_file3, "./cat/", classType='binary')
X_test3, y_test3 = get_processed_data(test_file3, "./cat/", classType='binary')

BatchSize=10
NumEpoch=10

from keras.models import Sequential
from keras.layers import Dense

classifier = Sequential()

classifier.add(Dense(units = 6, kernel_initializer = 'uniform', activation = 'relu', input_dim = len(X_train1[0])))
classifier.add(Dense(units = 6, kernel_initializer = 'uniform', activation = 'relu'))
classifier.add(Dense(units = 1, kernel_initializer = 'uniform', activation = 'sigmoid'))
classifier.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])

classifierHistory = classifier.fit(X_train1, y_train1, batch_size = BatchSize, epochs = NumEpoch)
loss, accuracy = classifier.evaluate(X_train1, y_train1)
print('Loss [0,1]: %.4f' % (loss), 'Accuracy [0,1]: %.4f' % (accuracy))

y_pred = classifier.predict(X_test1)
y_pred = (y_pred > 0.9)
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
cm = confusion_matrix(y_test1, y_pred)
print('Print the Confusion Matrix:')
print('[ TN, FP ]')
print('[ FN, TP ]=')
print(cm)


print('Plot the accuracy')
plt.plot(classifierHistory.history['accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train'], loc='upper left')
plt.savefig('accuracy_A.png')
plt.show()
print('Plot the loss')
plt.plot(classifierHistory.history['loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train'], loc='upper left')
plt.savefig('loss_A.png')
plt.show()