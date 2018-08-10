from keras.datasets import cifar100
from keras.applications import inception_v3
from keras.models import Sequential, Model
from keras.layers import Dense, Flatten
from keras.preprocessing.image import ImageDataGenerator
from keras.utils import to_categorical
from keras.preprocessing import image

from sklearn.model_selection import train_test_split
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2

(_, y_tr), (_, y_te) = cifar100.load_data(label_mode='coarse')
# this loads the class labels
(x_train, y_train), (x_test, y_test) = cifar100.load_data(label_mode='fine')

# create two mappings from coarse to fine and reverse
# example, superclass-> classes:
# {0: {4, 30, 55, 72, 95},
#  1: {1, 32, 67, 73, 91},
#  2: {54, 62, 70, 82, 92}}
mappings = defaultdict(set)
reverse_mappings = defaultdict(set)
for coarse, fine in zip(y_te, y_test):
    mappings[coarse[0]].add(fine[0])
    reverse_mappings[fine[0]].add(coarse[0])


# Splitting into train and validation
# Train: 40k, Val: 10k, Test: 10k
x_train, x_val, y_train, y_val = train_test_split(x_train,y_train, test_size=0.2)

batch_size = 32
epochs = 100
train_steps = len(x_train) // 32 + 1
val_steps = len(x_val) // 32 + 1
test_steps = len(x_test) // 32 + 1

train_list = [(f"temp/train/{cls}/{file}", eval(cls), [next(iter(reverse_mappings[eval(cls)[0]]))])
             for cls in os.listdir("temp/train")
             for file in os.listdir("temp/train/"+cls)]
val_list = [(f"temp/val/{cls}/{file}", eval(cls), [next(iter(reverse_mappings[eval(cls)[0]]))])
             for cls in os.listdir("temp/val")
             for file in os.listdir("temp/val/"+cls)]
test_list = [(f"temp/test/{cls}/{file}", eval(cls), [next(iter(reverse_mappings[eval(cls)[0]]))])
             for cls in os.listdir("temp/test")
             for file in os.listdir("temp/test/"+cls)]

# This function performs invalid transformations
def invalidate_image(img):

    # some faulty darkening
    if np.random.randint(0,2):
        img = 0.1*img - 10
    else:
        img = 0.2*img - 50

    return img

def get_data(file_list, batch_size=batch_size, create_fakes=True, **GeneratorKWARGS):

    index = 0
    max_index = len(file_list)
    while True:
        batch = file_list[index:index+batch_size]
        X = np.empty((batch_size, 256, 256, 3))
        y1 = np.empty((batch_size,101)) # class
        y2 = np.empty((batch_size,21)) # superclass
        y3 = np.empty((batch_size,122)) # multilabel

        # Create an ImageDataGenerator for data augmentation
        train_datagen = ImageDataGenerator(GeneratorKWARGS, rescale=1./255)

        fake_images_in_this_batch = np.random.randint(0,16)
        indices_of_random_images = np.random.randint(0,32, fake_images_in_this_batch)

        for i, (filename, cls, superclass) in enumerate(batch):

            X[i] = image.load_img(filename, target_size=(256, 256))

            if (i in indices_of_random_images) and (create_fakes):

                # Change image here
                X[i] = invalidate_image(X[i])

                cat_class = np.array(to_categorical(100, num_classes=101))
                cat_super = np.array(to_categorical(20, num_classes=21))
                y1[i] = cat_class
                y2[i] = cat_super
            else:
                cat_class = np.array(to_categorical(cls[0], num_classes=101))
                cat_super = np.array(to_categorical(superclass[0], num_classes=21))
                y1[i] = cat_class
                y2[i] = cat_super

            y3[i] = np.concatenate((cat_class.reshape((1,-1)),
                                    cat_super.reshape(1,-1)), axis=1)

        X, Y1 = train_datagen.flow(X, y1, batch_size=batch_size, shuffle=False).next()
        _, Y2 = train_datagen.flow(X, y2, batch_size=batch_size, shuffle=False).next()
        _, Y3 = train_datagen.flow(X, y3, batch_size=batch_size, shuffle=False).next()

        yield X, [Y1, Y2, Y3]

        index += batch_size
        # repeat from the start
        if index+batch_size >= max_index:
            index = 0


train_gen = get_data(train_list)
val_gen = get_data(val_list)
test_gen = get_data(test_list)
