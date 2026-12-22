# import libs
import cv2 #open cv
import numpy as np
import tensorflow
from google.colab.patches import cv2_imshow
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from keras.utils import np_utils
from tensorflow.keras.datasets import mnist

# loading images
(xtrain, ytrain),(xtest, ytest) = mnist.load_data()

# show one image
plt.imshow(xtrain[0], cmap='gray')
plt.title('Class: ' + str(ytrain[2]))


#show the pix quantity
#xtrain.shape


#changing dimensions
xtrain = xtrain.reshape(60000, 28*28)
#xtrain.shape

xtest = xtest.reshape(10000, 28*28)

#pre-procesing the images
#int->float
xtrain = xtrain.astype('float32')
xtest = xtest.astype('float32')

# We going to normalizate the data
#black pixels -> 0
#white pixels -> 1
#the closest number between both
xtrain = xtrain / 255
xtest = xtest / 255

#xtrain.max(), xtrain.min()

#sigmoid - 0 to 1 (2 classes)
#softmax - 0 to 1 (3 or more classes)
#ytrain -> classes or kind of values
ytrain = np_utils.to_categorical(ytrain)
ytest = np_utils.to_categorical(ytest)

#building and training the neural network
#( 784 + 10 ) / 2 = 397 -> it's not a rule but, could be helpfull in this case of examples of hidden layers
#784 neurones -> connecting to -> 397 next neuron's layer
#397 neurones -> connecting to -> 397 next neuron's layer
#397 neurones -> connecting to -> 10 result neuron's layer
network = Sequential()
network.add(Dense(input_shape = (784,),units = 397, activation = 'relu')) # first dense layer between the input (28*28) with the first hidden layer (397)
network.add(Dense(units = 397, activation = 'relu')) #second dense layer, connection between the first hidden layer, and the seccond hidden layer
network.add(Dense(units = 10, activation = 'softmax')) #last dense layer, connection between the second hidden layer, and the result to know which number it is, softmax give to us a probability

# the most part of problems doesn't needs a lot of dense layers, but all depends about the kind of problem, 'cause could be a biggest image and in that case we could
# need a biggest hidden layers
network.compile(loss='categorical_crossentropy', optimizer='adam', metrics = ['accuracy']) #compiling and building

history = network.fit(xtrain, ytrain, batch_size=128, epochs=50)


#evaluating the NN
history.history.keys()

plt.plot(history.history['loss'])

plt.plot(history.history['accuracy'])

network.evaluate(xtest, ytest) # to show the error and the real accuracy

predictions = network.predict(xtest) # to show all the probabilities to know each digit


#to show it
np.argmax(predictions[0])

#to show which one number it is
np.array_test[ytest[0]]

#ploting the number
plt.imshow(xtest[0].reshape[28,28], cmap='gray')
plt.title('Class: ' + str(ytest[0]))

#Classyfing a single image
test_image = cv2.imread('/content/digit.png')
cv2_imshow(test_image)
test_image.shape
test_image = cv2.resize(test_image, (28, 28))
test_image.shape
cv2_imshow(test_image)
test_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
test_image.shape
test_image = test_image.reshape(1, 28 * 28)
test_image.shape
test_image
test_image = test_image / 255
test_image
prediction = network.predict(test_image)
np.argmax(prediction)
