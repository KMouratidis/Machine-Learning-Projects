from __future__ import print_function
import json

from keras.applications.inception_v3 import InceptionV3
from inceptionv3layerbylayer import InceptionLBL
from keras.applications.xception import Xception
from keras.models import Model, model_from_json
from keras.layers import Dense, GlobalAveragePooling2D

from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D
from keras.layers.normalization import BatchNormalization

# create the base pre-trained model
def build_model(nthlayer, nb_classes, logdir, base_model='Xception', trainablelayers=True, weights='imagenet'):

    if base_model == 'InceptionV3':
        base_model = InceptionV3(weights=weights, include_top=False) # nthlayer=nthlayer, 
    elif base_model == 'InceptionLBL':
        base_model = InceptionLBL(nthlayer=nthlayer, weights=weights, include_top=False, input_shape=(224,224,3))
    elif base_model == 'Conv22':
        model = Sequential()
        model.add(Conv2D(32, (3, 3), padding='same', input_shape=x_train.shape[1:]))
        model.add(BatchNormalization())
        model.add(Activation(activation))
        model.add(Conv2D(64, (3, 3)))
        model.add(BatchNormalization())
        model.add(Activation(activation))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Dropout(0.5))
        base_model = model
    elif base_model == 'Xception':
        base_model = Xception(include_top=False, weights=weights, input_tensor=None, input_shape=None)
    else:
        raise ValueError('Model invalid')

    # add a global spatial average pooling layer
    x = base_model.output
    
    x = GlobalAveragePooling2D()(x)
    # let's add a fully-connected layer
    x = Dense(1024, activation='relu')(x)
    # and a logistic layer
    if nb_classes == 1:
        predictions = Dense(nb_classes, activation='linear')(x)
    else:
        predictions = Dense(nb_classes, activation='softmax')(x)

    # this is the model we will train
    model = Model(inputs=base_model.input, outputs=predictions)

    # first: train only the top layers (which were randomly initialized)
    # i.e. freeze all convolutional InceptionV3 layers
    for layer in base_model.layers:
        layer.trainable = trainablelayers

    return model


def save(model, tags, prefix):
    model.save_weights(prefix+".h5")
    # serialize model to JSON
    model_json = model.to_json()
    with open(prefix+".json", "w") as json_file:
        json_file.write(model_json)
    with open(prefix+"-labels.json", "w") as json_file:
        json.dump(tags, json_file)


def load(prefix):
    # load json and create model
    with open(prefix+".json") as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json)
    # load weights into new model
    model.load_weights(prefix+".h5")
    with open(prefix+"-labels.json") as json_file:
        tags = json.load(json_file)
    return model, tags


def compile(model):
    model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=["accuracy"])