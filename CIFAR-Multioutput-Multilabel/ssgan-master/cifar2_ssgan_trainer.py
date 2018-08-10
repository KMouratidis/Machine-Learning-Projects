# Implementation of Semi-Supervised Learning with Generative Adversarial Networks by Augustus Odena
# https://arxiv.org/pdf/1606.01583.pdf
# Also draws on UNSUPERVISED AND SEMI-SUPERVISED LEARNING WITH CATEGORICAL GENERATIVE ADVERSARIAL NETWORKS
# by Jost Tobias Springenberg
# https://arxiv.org/pdf/1511.06390.pdf
# Then based on STRIVING FOR SIMPLICITY: THE ALL CONVOLUTIONAL NET
# https://arxiv.org/pdf/1412.6806.pdf
# Code (c) Sam Russell 2017
# this reaches 81% val accuracy and 99.9% training accuracy (overfitting quite hard)
# it produces some passable images in the process though (not super high quality)

import base_trainer
from keras.models import Sequential, Model
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D, MaxPooling2D, UpSampling2D
from keras.layers import Input
from keras.layers.core import Activation, Reshape
from keras.layers.advanced_activations import LeakyReLU
from keras.layers.normalization import BatchNormalization
from keras.optimizers import Adam
from keras.activations import *
from keras.utils import to_categorical
import keras

from sklearn.model_selection import train_test_split
from collections import defaultdict
import matplotlib.pyplot as plt
from keras.preprocessing.image import ImageDataGenerator
from keras.datasets import cifar100
from keras.applications import inception_v3
from keras.preprocessing import image
import numpy as np
import os


def inception_style_model(num_classes=100, num_superclasses=20):
    model = inception_v3.InceptionV3(input_shape=(256,256,3))
    first_inception_layer = model.get_input_at(0)
    last_inception_layer = model.layers[-1].output

    ## 101, 21, and 122 because of the garbage class(es)
    ## Activations turned to linear to match original model
    output_class = Dense(num_classes+1, input_shape=(1000,), name="Class_Outputs",
                        activation="linear")(last_inception_layer)
    output_superclass = Dense(num_superclasses+1, input_shape=(1000,), name="Superclass_Outputs",
                        activation="linear")(last_inception_layer)
    output_multi = Dense(num_classes+num_superclasses+2, input_shape=(1000,), name="Multilabel_Outputs",
                        activation="linear")(last_inception_layer)

    master = Model(model.get_input_at(0), [output_class,
                                           output_superclass,
                                           output_multi])

    return master




def selu(x):
        """Scaled Exponential Linear Unit. (Klambauer et al., 2017)
        # Arguments
                x: A tensor or variable to compute the activation function for.
        # References
                - [Self-Normalizing Neural Networks](https://arxiv.org/abs/1706.02515)
        """
        alpha = 1.6732632423543772848170429916717
        scale = 1.0507009873554804934193349852946
        return scale * K.elu(x, alpha)

class CifarSsganTrainer(base_trainer.BaseTrainer):
    # img_rows = 32
    # img_cols = 32
    # img_channels = 3
    num_classes = [100, 20, 121]

    def build_models(self, input_shape):

        self.discriminator = inception_style_model()
        self.discriminator.summary()

        generator_input = Input(shape=(201,))
        x = Dense(1000)(generator_input)
        x = Activation(selu)(x)
        x = Dropout(0.5)(x)
        x = Dense(1000)(x)
        x = Activation(selu)(x)
        x = Dropout(0.5)(x)
        x = Dense(8*8*192)(x)
        x = Activation(selu)(x)
        x = Dropout(0.5)(x)
        if keras.backend.image_data_format() == 'channels_first':
            x = Reshape([192, 8, 8])(x)
        else:
            x = Reshape([8, 8, 192])(x)
        x = Conv2D(192, (1, 1), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = Dropout(0.2)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = Dropout(0.2)(x)
        x = Conv2D(96, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = Conv2D(96, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = Conv2D(96, (3, 3), padding='same')(x)
        #x = BatchNormalization()(x)
        x = Activation(selu)(x)
        x = Dropout(0.2)(x)

        x = UpSampling2D(size=(2, 2))(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = UpSampling2D(size=(2, 2))(x)

        x = Conv2D(3, (3, 3), padding='same')(x)
        generator_output = Activation('sigmoid')(x)

        self.generator = Model(generator_input, generator_output)
        self.generator.summary()

        self.generator.compile(loss='categorical_crossentropy',
                             optimizer=Adam(lr=1e-5, beta_1=0.5),
                             metrics=['accuracy'])

        self.discriminator.compile(loss='mean_squared_error',
                             optimizer=Adam(lr=1e-5, beta_1=0.5),
                             metrics=['accuracy'])

        self.real_image_model = self.discriminator

        self.fake_image_model = Model(generator_input,
                                      self.discriminator(self.generator.output))
        self.discriminator.trainable = False
        self.fake_image_model.compile(loss='mean_squared_error',
                                    optimizer=Adam(lr=1e-5, beta_1=0.5),
                                    metrics=['accuracy'])

    def load_data(self):
        raise Exception("This should not have been called")
        # self.cifar_data = cifar100.load_data()

    def load_training_data(self):
        raise Exception("This should not have been called")
        # #training_dataframe = pandas.read_csv(self.commandline_args.train)
        # #values = training_dataframe.values[:,1:]
        # #labels = training_dataframe.values[:,0]
        # (X_train, y_train), (X_test, y_test) = self.cifar_data
        #
        # shaped_labels = to_categorical(y_train, 101)
        # scaled_values = self.scale_values(X_train)
        # shaped_values = self.reshape_values(scaled_values)
        #
        # return shaped_values, shaped_labels

    def load_testing_data(self):
        raise Exception("This should not have been called")
        #testing_dataframe = pandas.read_csv(self.commandline_args.test)
        #values = testing_dataframe.values

        # (X_train, y_train), (X_test, y_test) = self.cifar_data
        # shaped_labels = to_categorical(y_test, self.num_classes+1)
        # scaled_values = self.scale_values(X_test)
        # shaped_values = self.reshape_values(scaled_values)
        #
        # return shaped_values, shaped_labels

if __name__ == "__main__":
    CifarSsganTrainer().run()
    # print(next(train_gen))
