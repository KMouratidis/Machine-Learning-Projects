# Implementation of Semi-Supervised Learning with Generative Adversarial Networks by Augustus Odena
# https://arxiv.org/pdf/1606.01583.pdf
# Also draws on UNSUPERVISED AND SEMI-SUPERVISED LEARNING WITH CATEGORICAL GENERATIVE ADVERSARIAL NETWORKS
# by Jost Tobias Springenberg
# https://arxiv.org/pdf/1511.06390.pdf
# Then based on STRIVING FOR SIMPLICITY: THE ALL CONVOLUTIONAL NET
# https://arxiv.org/pdf/1412.6806.pdf
# Builds on [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
# block building code from https://github.com/fchollet/deep-learning-models/blob/master/resnet50.py

# CIFAR10 reaches 81% val accuracy and 99.9% training accuracy (overfitting quite hard)
# it produces some passable images in the process though (not super high quality)
from __future__ import print_function
import seaborn as sns
import matplotlib.pyplot as plt
from glob import glob
import sys, os, time, math, json, shutil
import numpy as np
import pandas as pd; from pandas import Series, DataFrame as DF


import keras
from keras.models import Sequential, Model
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D, MaxPooling2D, UpSampling2D, AveragePooling2D
from keras.layers import Input
from keras import layers
from keras.layers.core import Activation, Reshape
from keras.layers.advanced_activations import LeakyReLU
from keras.layers.normalization import BatchNormalization
from keras.optimizers import Adam, SGD, RMSprop
from keras.activations import *
from keras.utils import to_categorical
from keras.datasets import mnist, cifar100
from keras.applications import inception_v3
from keras.preprocessing import image
from keras import backend as K
from keras.callbacks import ModelCheckpoint, History, EarlyStopping, TensorBoard, LearningRateScheduler, ReduceLROnPlateau, LambdaCallback, CSVLogger, Callback
from keras.backend.tensorflow_backend import set_session

from collections import defaultdict
import base_trainer
from attack import *
import time

# import net
# import dataaugmentation


def sum_binary_crossentropy(y_true, y_pred):
	return K.mean(K.binary_crossentropy(y_true, y_pred), axis=-1)

def flatten(l): return list(itertools.chain.from_iterable(l)) # flatten = lambda l: [item for sublist in l for item in sublist]
def delete(path):
	if os.path.isfile(path): os.remove(path)  # remove the file
	elif os.path.isdir(path): shutil.rmtree(path)  # remove dir and all contains
	else: pass # raise ValueError("file {} is not a file or dir.".format(path))

LR = 7e-4
max_data = None
batch_size = 64
input_dim = 32
patience = 20
patience_LR = 4
epochs = 300
N_classes, N_superclasses = 100, 20
outputs = '01'
choose_model = 'small'
write_dir = '/mnt/samsung/CV/Multilabel-CIFAR100/'
logdir    = write_dir + f'logs/7_1_out={outputs}_CNN_adam_LR{LR:.0e}/'

## TODO: REPLACED THESE
# LR          = 1e-4
# lrpatience  = 20
# patience    = 50
# filename    = '10:09_2_SGD='+str(LR)+'relu' # 14444 perfect for precision and recall at almost 90%
#
# layerfreeze = 0
# n = 224 # image dimension square
# batch_size = 64
# samples_per_epoch = 90000 #5*65000
# epochs = 5000 # per added layer training session
# steps_per_epoch = int(math.ceil(float(samples_per_epoch)/batch_size))
# DATAAUGMENTATION = 1 #[0, 1, 2, 3]
# num_classes = 1 # regression
# # PROBLEMTYPE = 3 # {1:regression, 2:binary, 3:ordinal, 4:classification}
# class_weight = {0:1, 1: 64302./6048, 2: 64302./12801, 3: 64302./1941, 4: 64302./1738} #{0:1, 1:10.57, 2:4.88, 3:29, 4:35}   'auto' #{0:1., 1:1005/332}
# # {0:1, 1:4, 2:4, 3:4, 4:4}
# # data_directory, model_file_prefix = sys.argv[1:]
# base = '/mnt/samsung/CV/DR/ssgan/'
# data_directory = base+'data/224/'
# traindir = base+'data/224/train/' #histogramequal
# testdir  = base+'data/224/test/'
# model_file_prefix = 'model'
# savedir = base+'logs/'+filename+'/'

## TODO: UNCOMMENT FROM HERE
# loaddir = '09'
# loaddir = os.path.dirname(glob(base+'logs/'+loaddir+'*/')[0]) + '/' if loaddir is not 0 else 0
# print(loaddir)
#
# if os.path.exists(savedir): shutil.rmtree(savedir) # OVERWRITES.  Be careful.
# os.makedirs(savedir+'src/') #os.makedirs(savedir)
# os.makedirs(savedir+'d/') #os.makedirs(savedir)
# os.makedirs(savedir+'g/') #os.makedirs(savedir)
# dir_script = os.path.dirname(os.path.abspath(__file__))
# for f in glob(dir_script+'/*.py'): shutil.copyfile(f, savedir+'src/'+os.path.basename(f))
#
# np.random.seed(0)
# np.set_printoptions(precision=2, suppress=True, threshold=40, linewidth=150, edgeitems=10) #threshold Total number of array elements which trigger summarization rather than full repr (default 1000).
## TODO: TILL HERE
# If you want to change input shape you may need
# to change the layers in the generator model

# Inception model from before
def get_model():
	# Base InceptionV3 model, arbitrary size, upscaling images performs resampling
	if choose_model=='Inception':
		model = inception_v3.InceptionV3(input_shape=(input_dim,input_dim,3))
	else:
		model = Sequential()
		model.add(Conv2D(32, (3, 3), padding='same', input_shape=(input_dim, input_dim, 3)))
		model.add(BatchNormalization())
		model.add(Activation('relu'))
		model.add(Conv2D(32, (3, 3)))
		model.add(Activation('relu'))
		model.add(MaxPooling2D(pool_size=(2, 2)))
		model.add(Dropout(0.25))

		model.add(Conv2D(64, (3, 3), padding='same'))
		model.add(BatchNormalization())
		model.add(Activation('relu'))
		model.add(Conv2D(64, (3, 3)))
		model.add(Activation('relu'))
		model.add(MaxPooling2D(pool_size=(2, 2)))
		model.add(Dropout(0.25))

		model.add(Flatten())
		model.add(Dense(512))
		model.add(BatchNormalization())
		model.add(Activation('relu'))
		model.add(Dropout(0.5))
		# model.add(Dense(nb_classes))
		# model.add(Activation('softmax'))
	first_inception_layer = model.get_input_at(0) # model.layers[0].input is ill-defined
	last_inception_layer = model.layers[-1].output
	print('model input output shapes:', model.input_shape, model.output_shape)

	# Create 3 different output tensors tied to the last inception layer
	output_superclass = Dense(N_superclasses, name="0", activation="softmax")(last_inception_layer) # input_shape=(1000,),
	output_class      = Dense(N_classes, name="1", activation="softmax")(last_inception_layer)
	output_multi      = Dense(N_classes+N_superclasses, name="2", activation="sigmoid")(last_inception_layer)

	# opt = SGD(lr=LR, decay=1e-6, momentum=0.9, nesterov=True)
	opt = Adam(lr=LR, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False)
	if outputs=='012':
		master = Model(model.get_input_at(0), [output_superclass, output_class, output_multi])
		master.compile(loss={"0":'categorical_crossentropy',
							"1":'categorical_crossentropy',
							"2":sum_binary_crossentropy}, # 'binary_crossentropy'
						optimizer=opt, metrics=['accuracy']) # sparse_categorical_accuracy
	elif outputs=='0':
		master = Model(model.get_input_at(0), [output_superclass])
		master.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
	elif outputs=='1':
		master = Model(model.get_input_at(0), [output_class])
		master.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
	elif outputs=='01':
		master = Model(model.get_input_at(0), [output_superclass, output_class])
		master.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
	return master


# tensorboard   = TensorBoard(log_dir=savedir+'/d', histogram_freq=0, write_graph=False, write_images=True)
checkpoint    = ModelCheckpoint(savedir+'bestcheckpoint_d.hdf5', monitor='val_loss', period=10, verbose=1, save_best_only=True) # {epoch:02d}-{val_acc:.2f}
earlystopping = EarlyStopping(monitor='val_loss', patience=patience)
lrplateau     = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=lrpatience, verbose=1, mode='auto', epsilon=0.0001, cooldown=0, min_lr=1e-7)
history       = History()
csvlogger     = CSVLogger(savedir+'csvlogger.csv', separator=',', append=True)
callbacks_d   = [checkpoint, earlystopping, lrplateau, history, csvlogger] # history,

# tensorboard   = TensorBoard(log_dir=savedir+'/g', histogram_freq=0, write_graph=False, write_images=True)
checkpoint    = ModelCheckpoint(savedir+'bestcheckpoint_g.hdf5', monitor='loss', period=10, verbose=1, save_best_only=True) # {epoch:02d}-{val_acc:.2f}
history       = History()
csvlogger     = CSVLogger(savedir+'csvlogger.csv', separator=',', append=True)
callbacks_g   = [checkpoint, history, csvlogger]

class SSganTrainer(base_trainer.BaseTrainer):

    num_classes = [100, 20, 121]

    def block(self, num_filters, num_layers, kernel_size, strides, input_tensor):
        x = Conv2D(num_layers, (1, 1), strides=strides)(input_tensor)
        x = Activation(activation)(x)
        x = Conv2D(num_filters, kernel_size, padding='same')(x)
        x = Activation(activation)(x)
        x = Conv2D(num_filters*4, (1, 1))(x)
        shortcut = Conv2D(num_filters*4, (1, 1), strides=strides,)(input_tensor)
        x = layers.add([x, shortcut])
        x = Activation(activation)(x)
        return x

    def build_models(self, input_shape):

        self.discriminator = get_model()

        # I could get this to work within a function due to errors
        # it says that layer metadata are not transmitted and the
        # Model() class cannot be used
        self.generator_input = Input(shape=(201,))
        x = Dense(1000)(self.generator_input)
        x = Activation(selu)(x)
        x = Dropout(0.5)(x)
        x = Dense(1000)(x)
        x = Activation(selu)(x)
        x = Dropout(0.5)(x)
        x = Dense(8*8*192)(x)
        x = Activation(selu)(x)
        x = Dropout(0.5)(x)
        x = Reshape([8, 8, 192])(x)
        x = Conv2D(192, (1, 1), padding='same')(x)
        x = Activation(selu)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = Dropout(0.2)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = Conv2D(192, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = Dropout(0.2)(x)
        x = Conv2D(96, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = Conv2D(96, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = Conv2D(96, (3, 3), padding='same')(x)
        x = Activation(selu)(x)
        x = Dropout(0.2)(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = UpSampling2D(size=(2, 2))(x)
        x = Conv2D(3, (3, 3), padding='same')(x)
        self.generator_output = Activation('sigmoid')(x)

        generator_model = Model(self.generator_input, self.generator_output)

        self.generator = generator_model

        # self.discriminator.summary()
        # self.generator.summary()

        optimizer = SGD(lr=LR, decay=0., momentum=.9, nesterov=True)
        # optimizer = Adam(lr=LR, beta_1=0.5)
        generator_optimizer = optimizer
        discriminator_optimizer = optimizer
        fake_optimizer = optimizer
        # generator_optimizer     = Adam(lr=LR, beta_1=0.5)
        # discriminator_optimizer = Adam(lr=LR, beta_1=0.5)
        # fake_optimizer          = Adam(lr=LR, beta_1=0.5)

        # TODO: Check if categorical_crossentropy is a better choice
        # Now I decided to use MSE to keep in line with the original
        # output activation function, but we can change both
        self.discriminator.compile(loss='mean_squared_error',
            optimizer=discriminator_optimizer, metrics=['accuracy']) # must compile before copying fake image model!!!
        self.generator.compile(loss='categorical_crossentropy',
            optimizer=generator_optimizer, metrics=['accuracy'])

        self.real_image_model = self.discriminator # realimages from discriminator

        self.fake_image_model = Model(self.generator_input,
                                      self.discriminator(self.generator.output))
        self.discriminator.trainable = False

        # same as above
        self.fake_image_model.compile(loss='mean_squared_error',
                                    optimizer=Adam(lr=1e-5, beta_1=0.5),
                                    metrics=['accuracy'])


    def one_pixel_attack(self, pixel=np.array([17, 18, 185, 36, 215])):
        """
        Attack specified pixel. Pixel format should be: X,Y,R,G,B
        """
        X, [Y0, Y1, Y2] = next(test_gen)

        # pick one image at random from the test set
        rnd_idx = np.random.choice(32)
        x, y0, y1, y2 = X[rnd_idx], Y0[rnd_idx], Y1[rnd_idx], Y2[rnd_idx]

        true_class0 = np.argmax(y0)
        true_class1 = np.argmax(y1)
        prior_confidences = self.discriminator.predict(x.reshape((1,256,256,3)))

        success0 = attack_success(pixel, x, true_class0, self.discriminator, 0, verbose=True)
        print('Prior confidence', prior_confidences[0][0][true_class0])
        print('Attack success:', success0 == True)

        success1 = attack_success(pixel, x, true_class1, self.discriminator, 1, verbose=True)
        print('Prior confidence', prior_confidences[1][0][true_class1])
        print('Attack success:', success1 == True)

        time.sleep(10)


    def load_data(self):
        raise Exception("This should not have been called. I have implemented my own generator")

        self.cifar_data = cifar100.load_data()
        self.cifar_data = cifar10.load_data()

    def load_training_data(self):
        raise Exception("This should not have been called. I have implemented my own generator")

        #training_dataframe = pandas.read_csv(self.commandline_args.train)
        #values = training_dataframe.values[:,1:]
        #labels = training_dataframe.values[:,0]
        (X_train, y_train), (X_test, y_test) = self.cifar_data
        if num_classes == 1: # regression
            Y_test = y_test
        else: # one-hot even if binary
            Y_test = to_categorical(y_train, num_classes+1)
        scaled_values = self.scale_values(X_train)
        X_train = self.reshape_values(scaled_values)
        return X_train[:6000], Y_test[:6000]

    def load_testing_data(self):
        raise Exception("This should not have been called. I have implemented my own generator")

        #testing_dataframe = pandas.read_csv(self.commandline_args.test)
        #values = testing_dataframe.values

        (X_train, y_train), (X_test, y_test) = self.cifar_data
        if num_classes == 1:
            Y_test = y_test
        else:
            Y_test = to_categorical(y_test, num_classes+1)
        scaled_values = self.scale_values(X_test)
        X_test = self.reshape_values(scaled_values)
        return X_test, Y_test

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

# TODO: UNCOMMENT HERE
# This needs to be down here since SSganTrainer is used
if __name__ == "__main__":
    SSganTrainer(
        #savedir=savedir, loaddir=loaddir,
        batch_size = 64,
        epochs     = 5000,
        validation_percentage=.99,
        patience   = 12,
        lrpatience = 3,
        reduceLR   = .5 # multiplicative factor
        ).run()#savedir, loaddir, callbacks_d, callbacks_g)
