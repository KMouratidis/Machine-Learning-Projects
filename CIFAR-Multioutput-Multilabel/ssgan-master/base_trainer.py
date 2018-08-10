from __future__ import print_function
import sys, os, time, math, json, shutil
import numpy as np
import sklearn.metrics as sklm
import pandas as pd; from pandas import Series, DataFrame as DF
import argparse
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns
sns.set(style='whitegrid')
from custom_utils import train_gen, val_gen, test_gen, train_list, val_list, test_list

import keras
from keras import backend as K
from keras.utils import to_categorical

import logging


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


class BaseTrainer:

  batch_size = 32
  # TODO: Changed epochs for convenience
  epochs = 20
  validation_percentage = 0.99


  def __init__(self, #savedir, loaddir,
    batch_size, epochs, validation_percentage,
    patience, lrpatience, reduceLR):
    # set up commandline arguments
    self.parser = argparse.ArgumentParser()
    self.parser.add_argument('--save', help='save to file (default false)', default=True, action='store_true')
    self.parser.add_argument('--load', help='load from file (default false)', default=True, action='store_true')
    #self.parser.add_argument('--train', help='training data CSV', required=True)
    #self.parser.add_argument('--test', help='test data CSV', required=True)
    #self.parser.add_argument('--output', help='output data CSV', required=True)
    # self.savedir = savedir
    # self.loaddir = loaddir
    self.batch_size = batch_size
    self.epochs = epochs
    self.validation_percentage = validation_percentage
    self.patience = patience
    self.lrpatience = lrpatience
    self.reduceLR = reduceLR

    # self.logging = logging
    # self.logging.basicConfig(level=logging.DEBUG,
    #                 format='%(asctime)s %(name)-12s %(levelname)-8s %(message)s',
    #                 datefmt='%y-%m-%d %H:%M',
    #                 filename=self.savedir+'log.log',
    #                 filemode='w')
    # self.logger = logging.getLogger(__name__)
    # self.logger.addHandler(logging.StreamHandler())
    # pass

  def run(self, callbacks_d=None, callbacks_g=None, ):
    # self.load_args()
    # self.load_data()
    # X_train, Y_train = self.load_training_data()
    # X_test, Y_test   = self.load_testing_data()
    # X_train, X_val   = self.split_data(X_train)
    # Y_train, Y_val   = self.split_data(Y_train)
    #X_train = X_train[:1000]
    #Y_train = Y_train[:1000]

    images_shape =  (256,256,3)
    print('\n - Shapes values, train, val:', (len(train_list),256,256,3),
          (len(val_list),256,256,3), '\n')

    self.build_models(input_shape=images_shape)

    # if self.commandline_args.load:
    #   try:
    #     self.discriminator.load_weights(loaddir+"discriminator.h5", by_name=True)
    #     self.generator.load_weights(loaddir+"generator.h5", by_name=True)
    #     print(' - Successfully loaded model weights:', loaddir)
    #   except Exception as e:
    #     print('\n - Fail to load existing model weights!')

    # training
    lowestval_loss = 10000
    val_loss_noimprovement_count = 0
    lrpatience_count = 0
    savemodels_count = 0
    num_samples = len(train_list)
    #num_fakes = int(num_samples / self.num_classes)
    #num_fakes = num_samples
    num_to_train = num_samples
    num_fakes_for_discriminator = 32
    num_fakes_for_generator = num_fakes_for_discriminator
    for i in range(self.epochs):
      start = time.time()
      for offset in range(0, num_samples+1, num_to_train)[:-1]: # offset=[0, num_samples][:-1] = [0]
        # we want the discriminator to guess the fakes
        # print("generating images")

        X, Y, train_list, test_list = get_data(write_dir)
    	train_gen = custom_train_generator(train_list)
    	val_gen   = custom_train_generator(test_list)

        fake_categories0 = np.random.choice(self.num_classes[0], num_fakes_for_generator)
        fake_categories1 = np.random.choice(self.num_classes[1], num_fakes_for_generator)
        fake_categories2 = np.random.choice(self.num_classes[2], num_fakes_for_generator)

        fake_vectors0 = to_categorical(fake_categories0, self.num_classes[0]+1)
        fake_vectors1 = to_categorical(fake_categories1, self.num_classes[1]+1)
        fake_vectors2 = to_categorical(fake_categories2, self.num_classes[2]+1)

        random_value_part = np.random.uniform(0,1,size=[num_fakes_for_generator,100])

        fake_values = np.concatenate((fake_vectors0, random_value_part), axis=1)

        fake_labels0 = to_categorical(np.full((num_fakes_for_generator, 1), self.num_classes[0]))
        fake_labels1 = to_categorical(np.full((num_fakes_for_generator, 1), self.num_classes[1]))
        fake_labels2 = to_categorical(np.full((num_fakes_for_generator, 1), self.num_classes[2]))

        # Generator predicts 1 image
        fake_images = self.generator.predict(fake_values[:num_fakes_for_discriminator], verbose=0)

        # but we have 3 label arrays for the discriminator
        XX = np.concatenate((training_value_batch, fake_images))
        YY0 = np.concatenate((training_label_batch[0], fake_labels0[:num_fakes_for_discriminator]))
        YY1 = np.concatenate((training_label_batch[1], fake_labels1[:num_fakes_for_discriminator]))
        YY2 = np.concatenate((training_label_batch[2], fake_labels2[:num_fakes_for_discriminator]))

        # TODO: changed verbose to 1 so that I can verify it is training
        # print("training discriminator")
        # print('training_label_batch, fake_labels:', training_label_batch.shape, fake_images.shape)

        self.discriminator.trainable = True
        self.real_image_model.fit(XX, [YY0, YY1, YY2],
            batch_size=self.batch_size, epochs=1, verbose=1, callbacks=callbacks_d,
            validation_data=(X_val, [y1_val,y2_val,y3_val]), shuffle=True, class_weight=None, )

        # TODO: changed verbose to 1 so that I can verify it is training
        # we want the discriminator to guess the category we injected
        # print("training generator")
        self.discriminator.trainable = False
        self.fake_image_model.fit(fake_values, [fake_vectors0, fake_vectors1, fake_vectors2],
            batch_size=self.batch_size, epochs=1, verbose=1, callbacks=callbacks_g,
            shuffle=True, class_weight=None, )

        #self.one_pixel_attack()


  def one_pixel_attack(self, pixel=np.array([17, 18, 185, 36, 215])):
      raise NotImplemented("A subclass needs to implement this method")


## TODO: Everything below here doesn't actually have to do with the model
#       savemodels_count += 1
#       modelsaved = ''
#       if i % 1 == 0: # evaluate
#         val_loss, loss, val_acc, acc, lr, loss_g, acc_g, lr_g = self.test_results(i, X_val, Y_val, self.savedir)
#
#         ### Early Stopping
#         if val_loss < lowestval_loss: # if BEST. early stopping checks on val_loss
#           lowestval_loss = val_loss
#           val_loss_noimprovement_count = 0
#           plateaumsg = ''
#
#           if self.commandline_args.save and savemodels_count>5: # checkpoint data
#             self.generator.save_weights(self.savedir+"generator.h5")
#             self.discriminator.save_weights(self.savedir+"discriminator.h5")
#             savemodels_count = 0
#             modelsaved = ' checkpoint'
#
#         else: # no improvement
#           val_loss_noimprovement_count += 1
#           plateaumsg = ' * '+str(val_loss_noimprovement_count)
#           lrpatience_count += 1
#           if val_loss_noimprovement_count >= self.lrpatience and lrpatience_count >= self.lrpatience: # lower learning rate
#             self.discriminator.optimizer.lr *= self.reduceLR
#             self.generator.optimizer.lr *= self.reduceLR
#             self.fake_image_model.optimizer.lr *= self.reduceLR
#             lrpatience_count = 0
#           if val_loss_noimprovement_count >= self.patience:
#             self.logger.info('Early stopping.  val_loss_noimprovement_count, patience:',
#                   val_loss_noimprovement_count, '>=', self.patience)
#             break
#
#         # if val_loss > 2 * loss: # early stopping criterion since callback does not work properly.  If overfitting.
#         #   print('Early stopping.  val_loss > 2*loss.  Overfitting.')
#         #   break
#         self.logger.info('Epoch: {} \t val_acc: {:.2f}%  best val-loss gen: {:.4f} {:.4f}-{:.4f} {:.4f}\t LR: {:.1e}  {:d}s'.format(
#             i, 100.*val_acc, min(lowestval_loss, val_loss), val_loss, loss, loss_g, lr, int(time.time()-start), ) + plateaumsg + modelsaved)
#
#       if i % 20 == 0 and i != 0: # save
#         self.save_results(self.savedir+"test_%d_%d.png" % (i, offset))
#
#     #self.test_results(X_test, Y_test)
#
#   def test_results(self, epoch, X_test, Y_test):
#     predictions = self.discriminator.predict(X_test) # (len(Y_test), numclasses)
#     if Y_test.shape[1] != 1:
#       Y_test = np.argmax(Y_test, axis=1) # reverse one-hot
#       predictions = np.argmax(predictions, axis=1) # (len(Y_test))
#     if not os.path.isfile(self.savedir+'predictions.csv'):
#       df = DF(Y_test).T
#       df.to_csv(self.savedir+'predictions.csv') # (L, 1)
#     a = pd.read_csv(self.savedir+'predictions.csv', index_col=0).values # must have index_col=0!!!
#     df = DF(data=predictions, columns=[epoch]).T.values
#     df = DF(np.concatenate([a, df]))
#     df.to_csv(self.savedir+'predictions.csv')
#
#     # Now plot csvlogger file.  File is alternating discriminator+generator
#     csvlogger = pd.read_csv(self.savedir+'csvlogger.csv')
#     discrim = csvlogger.iloc[::2]
#     generat = csvlogger.iloc[1:].iloc[::2]
#     generat = generat.rename(columns={'loss':'gen_loss', 'acc':'gen_acc', 'lr':'gen_lr'})
#
#     if epoch >= 1:
#       fig, ax = plt.subplots(nrows=3, ncols=2, figsize=(2*4, 3*4))
#       vals = csvlogger[['val_loss', 'loss']].values
#       ylim = (np.nanmin(vals)-1e-8, np.nanmax(vals)+1e-8)
#
#       discrim[['val_loss', 'loss']].plot(title='Loss', logy=True, ylim=ylim, alpha=.8, style='.-', ax=ax[0,0])
#       generat[['gen_loss']].plot(logy=True, ylim=ylim, alpha=.8, style='.-', ax=ax[0,0])
#       plt.setp(ax[0,0].get_yticklabels(), visible=True)
#       discrim[['val_acc', 'acc']].plot(title='Accuracy', alpha=.8, style='.-', ax=ax[1,0])
#       generat[['gen_acc']].plot(alpha=.8, style='.-', ax=ax[1,0])
#
#       discrim[['lr']].plot(logy=True, title='Learning rate', alpha=.8, style='.-', ax=ax[2,0])
#       generat[['gen_lr']].plot(logy=True, alpha=.8, style='.-', ax=ax[2,0])
#
#       confusion = sklm.confusion_matrix(Y_test, predictions)
#       sns.heatmap(DF(confusion).T, ax=ax[0,1], annot=True, fmt='d', annot_kws={'size':9}, cmap='Blues', cbar=False)
#       ax[0,1].set_title('Confusion matrix: Predicted vs True')
#
#       discrim[['val_loss', 'loss']].plot(title='Loss', logy=False, ylim=ylim, alpha=.8, style='.-', ax=ax[2,1])
#       generat[['gen_loss']].plot(logy=False, ylim=ylim, alpha=.8, style='.-', ax=ax[2,1])
#
#       fig.savefig(self.savedir+'plot.png', dpi=150)
#       plt.close('all')
#
#     val_loss, loss, val_acc, acc, lr = discrim.iloc[-1][['val_loss', 'loss', 'val_acc', 'acc', 'lr']].values
#     loss_g, acc_g, lr_g = generat.iloc[-1][['gen_loss', 'gen_acc', 'gen_lr']].values
#     return val_loss, loss, val_acc, acc, lr, loss_g, acc_g, lr_g
#
#   def save_results(self, filename):
#     # save some samples as png files
#     fake_categories = np.random.choice(self.num_classes,16)
#     fake_vectors = to_categorical(fake_categories, self.num_classes+1)
#     random_value_part = np.random.uniform(0,1,size=[16,100-(self.num_classes+1)])
#     fake_values = np.concatenate((fake_vectors, random_value_part), axis=1)
#     #fake_values = np.random.uniform(0,1,size=[16,100])
#     images = self.generator.predict(fake_values)
#     plt.figure(figsize=(10,10))
#
#     for i in range(images.shape[0]):
#       plt.subplot(4, 4, i+1)
#       image = images[i, :, :, :]
#       if self.img_channels == 1:
#         image = np.reshape(image, [self.img_rows, self.img_cols])
#       elif K.image_data_format() == 'channels_first':
#         image = image.transpose(1,2,0)
#       # implicit no need to transpose if channels are last
#       plt.imshow(image, cmap='gray')
#       plt.axis('off')
#     plt.tight_layout()
#     plt.savefig(filename)
#     plt.close('all')
#
#   def load_args(self):
#     self.commandline_args = self.parser.parse_args()
#
#   def scale_values(self, values):
#     return values.astype('float32') / 255.
#
#   def reshape_values(self, values):
#     # TODO make it work when data comes pre-shaped
#     if K.image_data_format() == 'channels_first':
#         X_train = values.reshape(values.shape[0], self.img_channels, self.img_rows, self.img_cols)
#     else:
#         X_train = values.reshape(values.shape[0], self.img_rows, self.img_cols, self.img_channels)
#     return X_train
#
#   def split_data(self, data):
#     landmark = int(data.shape[0] * self.validation_percentage)
#     return data[:landmark], data[landmark:]
#
#   def build_models(self, input_shape):
#     raise NotImplementedError("Must be implemented by subclass")
#
#
# def dfappend(df, csvFilePath, index=False, sep=","):
#   if not os.path.isfile(csvFilePath): # if doesn't exist
#     df.to_csv(csvFilePath, mode='a', index=index, sep=sep)
#   elif len(df.columns) != len(pd.read_csv(csvFilePath, nrows=1, sep=sep).columns):
#     raise Exception("Columns do not match!! Dataframe has " + str(len(df.columns)) + " columns. CSV file has " + str(len(pd.read_csv(csvFilePath, nrows=1, sep=sep).columns)) + " columns.")
#   elif not (df.columns == pd.read_csv(csvFilePath, nrows=1, sep=sep).columns).all():
#     raise Exception("Columns and column order of dataframe and csv file do not match!!")
#   else:
#     df.to_csv(csvFilePath, mode='a', index=index, sep=sep, header=False)
