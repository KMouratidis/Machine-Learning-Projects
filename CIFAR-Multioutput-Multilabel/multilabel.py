import os
import numpy as np
import random
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from tqdm import tqdm, trange
from glob import glob
import shutil
from PIL import Image
import pandas as pd; from pandas import Series, DataFrame as DF
from collections import OrderedDict as OD

import keras
from keras import backend as K
from keras.datasets import cifar100
from keras.applications import inception_v3
from keras.models import Sequential, Model
from keras.layers import Dense, Flatten, Activation, BatchNormalization, MaxPooling2D, Dropout
from keras.preprocessing.image import ImageDataGenerator
from keras.preprocessing import image
from keras.utils import to_categorical
from keras.optimizers import SGD, RMSprop, Adam
from keras.layers.convolutional import Conv1D, UpSampling1D, Conv2D, UpSampling2D, Conv3D
from keras.callbacks import ModelCheckpoint, History, EarlyStopping, TensorBoard, LearningRateScheduler, ReduceLROnPlateau, LambdaCallback, CSVLogger, Callback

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

CIFAR100_LABELS_LIST = [
	'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
	'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
	'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
	'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
	'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
	'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
	'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
	'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
	'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
	'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
	'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
	'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
	'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
	'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm']

def get_data(write_dir, write_to_file=False):
	(_, y_tr), (_, y_te) = cifar100.load_data(label_mode='coarse') # load images
	(x_train, y_train), (x_test, y_test) = cifar100.load_data(label_mode='fine')
	x_train, y_tr, y_train = x_train[:max_data], y_tr[:max_data], y_train[:max_data]
	X = {'train': x_train, 'test': x_test}
	Y = {'train': [f'{i[0]},{j[0]}' for i,j in zip(y_tr, y_train)], 'test': [f'{i[0]},{j[0]}' for i,j in zip(y_te, y_test)]}
	print(f'y_test {Y["train"][:2]} {X["test"][0].shape}')

	for folder in ['train', 'test']: # save images
		if write_to_file:
			delete(write_dir+folder)
		if not os.path.exists(write_dir+folder):
			os.makedirs(f'{write_dir}{folder}')
			for i in trange(len(Y[folder])): # tqdm(zip(X[folder], Y[folder].reshape(-1)), total=len(Y[folder])):
				label = Y[folder][i]
				if not os.path.exists(f'{write_dir}{folder}/{label}'):
					os.mkdir(f'{write_dir}{folder}/{label}')
				Image.fromarray(X[folder][i]).save(f'{write_dir}{folder}/{label}/{i}.JPG')
			print(f'label {folder} {label}')

	train_list = [(f, os.path.dirname(f).split('/')[-1].split(',')) for f in glob(f'{write_dir}train/**/*.JPG')]
	test_list  = [(f, os.path.dirname(f).split('/')[-1].split(',')) for f in glob(f'{write_dir}test/**/*.JPG')]
	# print('test_list', [label[1] for label in test_list][:30])
	return X, Y, train_list, test_list

def custom_train_generator(file_list, batch_size=batch_size, **GeneratorKWARGS):
	max_index = len(file_list)
	index = 0
	while True:
		batch = random.choices(file_list, k=batch_size)
		XX = np.empty((batch_size, input_dim, input_dim, 3))
		y0 = np.empty((batch_size, N_superclasses)) # class
		y1 = np.empty((batch_size, N_classes)) # superclass
		y2 = np.empty((batch_size, N_classes+N_superclasses)) # multilabel

		train_datagen = ImageDataGenerator(rescale=1/255., # GeneratorKWARGS
			featurewise_center=False, featurewise_std_normalization=False,
			samplewise_center=False,  samplewise_std_normalization=False,
			zca_whitening=False, rotation_range=0,
			width_shift_range=0, height_shift_range=0,
			horizontal_flip=True, vertical_flip=False,
			zoom_range=0., channel_shift_range=0., fill_mode='nearest')

		for i, (filename, labels) in enumerate(batch): # cls, superclass
			XX[i]  = image.load_img(filename, target_size=(input_dim, input_dim))
			label1 = np.array(to_categorical(labels[0], num_classes=N_superclasses))
			label2 = np.array(to_categorical(labels[1], num_classes=N_classes))
			y0[i] = label1
			y1[i] = label2
			y2[i] = np.concatenate((label1.reshape((1,-1)), label2.reshape(1,-1)), axis=1)
		XX, Y0 = train_datagen.flow(XX, y0, batch_size=batch_size, shuffle=False).next()
		_, Y1 = train_datagen.flow(XX, y1, batch_size=batch_size, shuffle=False).next()
		_, Y2 = train_datagen.flow(XX, y2, batch_size=batch_size, shuffle=False).next()

		index += batch_size
		# repeat from the start
		if index+batch_size >= max_index:
			index = 0

		if outputs=='012':
			yield XX, [Y0, Y1, Y2]
		elif outputs=='0':
			yield XX, Y0
		elif outputs=='1':
			yield XX, Y1
		elif outputs=='01':
			yield XX, [Y0, Y1]
		else:
			raise Exception

def sum_binary_crossentropy(y_true, y_pred):
	return K.mean(K.binary_crossentropy(y_true, y_pred), axis=-1)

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


def main():
	print(logdir)
	delete(logdir)
	os.mkdir(logdir)
	shutil.copy(__file__, logdir)

	X, Y, train_list, test_list = get_data(write_dir)
	train_gen = custom_train_generator(train_list)
	val_gen   = custom_train_generator(test_list)
	print('Data writing finished. Loading model...')

	model = get_model()

	print('Loaded model. Training...')
	# checkpoint    = ModelCheckpoint(logdir + 'bestcheckpoint' +'.hdf5',
	# 				monitor='val_loss', period=20, verbose=1, save_best_only=True) # {epoch:02d}-{val_acc:.2f}
	class Prediction_History(Callback):
		def __init__(self):
			self.pred_hist = OD()
		def on_epoch_end(self, epoch, logs={}):
			y_pred = self.model.predict(X['test'])
			if len(outputs)==1:
				y_pred = [y_pred] # wrap in list to make it like multiple
			categories = {i: np.argmax(y_pred[i], axis=1) for i in range(len(outputs))}
			print(f'y_pred {y_pred[0].shape} {[v[:10] for v in list(categories.values())]}')
			self.pred_hist[epoch] = {k: ','.join([str(vv) for vv in v]) for k, v in categories.items()}
			df = DF(self.pred_hist)
			df.T.to_csv(f'{logdir}prediction_history.csv')

			df = pd.read_csv(f'{logdir}csvlogger.csv', index_col='epoch')

			fig, ax = plt.subplots(nrows=3, ncols=2, figsize=(2.5*4, 4*4))
			loop = [''] if len(outputs)==1 else ['']+[c+'_' for c in outputs]
			for i in loop:
				if (len(outputs)>1 and i!='') or (len(outputs)==1 and i==''):
					df[[f'val_{i}acc']].plot(ax=ax[0,0], alpha=.8, style='.-')
					df[[f'{i}acc']].plot(ax=ax[0,0], alpha=.4, style='-')
				df[[f'val_{i}loss']].plot(ax=ax[1,0], alpha=.8, style='.-', logy=True)
				df[[f'{i}loss']].plot(ax=ax[1,0], alpha=.4, style='4-', logy=True)
			df[['lr']].plot(ax=ax[2,0], alpha=.8, style='.-', logy=True)
			fig.savefig(f'{logdir}prediction_history.png', dpi=150)
			plt.close('all')

	tensorboard   = TensorBoard(log_dir=logdir, histogram_freq=0, write_graph=False, write_images=False)
	earlystopping = EarlyStopping(monitor='val_loss', patience=patience)
	lrplateau     = ReduceLROnPlateau(monitor='val_loss', factor=0.2,
					patience=patience_LR, verbose=1, mode='auto', min_delta=0.0001, cooldown=0, min_lr=1e-7)
	history       = History()
	csvlogger     = CSVLogger(logdir+'csvlogger.csv', separator=',', append=True)
	pred_hist     = Prediction_History()

	h = model.fit_generator(train_gen, verbose=1,
		callbacks=[tensorboard, earlystopping, lrplateau, history, csvlogger, pred_hist],
		steps_per_epoch=len(X['train']) // batch_size + 1,
		validation_data=val_gen, validation_steps=len(X['test']) // batch_size + 1,
		epochs=epochs, workers=1, use_multiprocessing=True)

	print(h.history.keys())
	'''
	def plot_history(h=h):
		plt.figure(figsize=(12,8))
		if 0 in outputs:
			plt.plot(h.history[f"{i}_acc"], "r.", label="TRAIN SUPER")
			plt.plot(h.history["val_0_acc"], "r-", label="VAL SUPER")
		if 1 in outputs:
			plt.plot(h.history["1_acc"], "b.", label="TRAIN CLASS")
			plt.plot(h.history["val_1_acc"], "b-", label="VAL CLASS")
		if 2 in outputs:
			plt.plot(h.history["2_acc"], "g.", label="TRAIN MULTI")
			plt.plot(h.history["val_2_acc"], "g-", label="VAL MULTI")
		plt.legend()
		plt.show();

	plot_history() # Uncomment to plot

	*losses, cls_acc, superclass_acc, multi_acc = master.evaluate_generator(val_gen, steps=len(X['test']) // batch_size + 1)
	print("Test set performance:")
	print("-- Class accuracy:", cls_acc)
	print("-- Superclass accuracy:", superclass_acc)
	print("-- Multi accuracy:", multi_acc)

	print("\nRunning an example...")
	X_tt, (y1,y2,y3) = next(val_gen)
	y1_pred, y2_pred, y3_pred = master.predict(X[20].reshape((1,input_dim,input_dim,3)))
	print('y1_pred, y2_pred, y3_pred =', y1_pred, y2_pred, y3_pred)
	plt.imshow(X_tt[20])
	plt.title(f"Predicted class: {CIFAR100_LABELS_LIST[np.argmax(y1_pred[0])]}, {CIFAR100_LABELS_LIST[Y[20]]}")
	plt.show()
	'''
	print('The End')

if __name__ == '__main__':
	main()
