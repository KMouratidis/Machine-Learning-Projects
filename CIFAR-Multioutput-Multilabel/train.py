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

# These are the ordered labels, I don't have the superclasses
# but it shouldn't be too hard to add them manually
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
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
    'worm'
]

# this is just to get the superclass labels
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

# The following three statements create the directory structure
# This doesn't really matter since a list of image paths is
# loaded into memory and images are read by path
if not os.path.exists("temp/train"):
    i = 0
    os.mkdir("temp/train")
    for im, label in zip(x_train, y_train):
        im = Image.fromarray(im)
        if not os.path.exists(f"temp/train/{label}"):
            os.mkdir(f"temp/train/{label}")
        im.save(f"temp/train/{label}/{i}.jpg")
        i += 1

if not os.path.exists("temp/val"):
    i = 0
    os.mkdir("temp/val")
    for im, label in zip(x_val, y_val):
        im = Image.fromarray(im)
        if not os.path.exists(f"temp/val/{label}"):
            os.mkdir(f"temp/val/{label}")
        im.save(f"temp/val/{label}/{i}.jpg")
        i += 1

if not os.path.exists("temp/test"):
    i = 0
    os.mkdir("temp/test")
    for im, label in zip(x_test, y_test):
        im = Image.fromarray(im)
        if not os.path.exists(f"temp/test/{label}"):
            os.mkdir(f"temp/test/{label}")
        im.save(f"temp/test/{label}/{i}.jpg")
        i += 1

# Reading the 3 lists of images
train_list = [(f"temp/train/{cls}/{file}", eval(cls), [next(iter(reverse_mappings[eval(cls)[0]]))])
             for cls in os.listdir("temp/train")
             for file in os.listdir("temp/train/"+cls)]
val_list = [(f"temp/val/{cls}/{file}", eval(cls), [next(iter(reverse_mappings[eval(cls)[0]]))])
             for cls in os.listdir("temp/val")
             for file in os.listdir("temp/val/"+cls)]
test_list = [(f"temp/test/{cls}/{file}", eval(cls), [next(iter(reverse_mappings[eval(cls)[0]]))])
             for cls in os.listdir("temp/test")
             for file in os.listdir("temp/test/"+cls)]


# Configuration
batch_size = 32
epochs = 100
train_steps = len(x_train) // 32 + 1
val_steps = len(x_val) // 32 + 1
test_steps = len(x_test) // 32 + 1

# generator factory function
def custom_train_generator(file_list, batch_size=batch_size, **GeneratorKWARGS):

    index = 0
    max_index = len(file_list)
    while True:
        batch = file_list[index:index+batch_size]
        X = np.empty((batch_size, 150, 150, 3))
        y1 = np.empty((32,100)) # class
        y2 = np.empty((32,20)) # superclass
        y3 = np.empty((32,120)) # multilabel

        # Create an ImageDataGenerator for data augmentation
        train_datagen = ImageDataGenerator(GeneratorKWARGS, rescale=1./255)

        for i, (filename, cls, superclass) in enumerate(batch):
            X[i] = image.load_img(filename, target_size=(150, 150))
            cat_class = np.array(to_categorical(cls[0], num_classes=100))
            cat_super = np.array(to_categorical(superclass[0], num_classes=20))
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

# and the generators...
train_gen = custom_train_generator(train_list)
val_gen = custom_train_generator(val_list)
test_gen = custom_train_generator(test_list)

# Base InceptionV3 model, arbitrary size, upscaling images performs resampling
model = inception_v3.InceptionV3(input_shape=(150,150,3))

# Getting the input and output tensors to use for the Functional API
first_inception_layer = model.get_input_at(0) # model.layers[0].input is ill-defined
last_inception_layer = model.layers[-1].output

# Create 3 different output tensors tied to the last inception layer
output_class = Dense(100, input_shape=(1000,), name="Class_Outputs",
                     activation="softmax")(last_inception_layer)
output_superclass = Dense(20, input_shape=(1000,), name="Superclass_Outputs",
                          activation="softmax")(last_inception_layer)
output_multi = Dense(120, input_shape=(1000,), name="Multilabel_Outputs",
                     activation="sigmoid")(last_inception_layer)

# Combining inputs and outputs)
master = Model(model.get_input_at(0), [output_class, output_superclass, output_multi])

# Compile model, define loss/metrics functions per output
# defining only one would be possible as well: loss="categorical_crossentropy"
master.compile(loss={"Class_Outputs":'categorical_crossentropy',
                     "Superclass_Outputs":'categorical_crossentropy',
                     "Multilabel_Outputs":"categorical_crossentropy"},
              optimizer='adam',
              metrics=['accuracy'])

# fit the model and save history details
h = master.fit_generator(
    train_gen, steps_per_epoch=train_steps,
    validation_data=val_gen, validation_steps=val_steps,
    epochs=epochs, verbose=1)

# optional plotting of metrics
def plot_history(h=h):
    plt.figure(figsize=(12,8))
    plt.plot(h.history["Class_Outputs_acc"], "r-", label="TRAIN CLASS")
    plt.plot(h.history["Superclass_Outputs_acc"], "b-", label="TRAIN SUPER")
    plt.plot(h.history["Multilabel_Outputs_acc"], "g-", label="TRAIN MULTI")
    plt.plot(h.history["val_Class_Outputs_acc"], "r--", label="VAL CLASS")
    plt.plot(h.history["val_Superclass_Outputs_acc"], "b--", label="VAL SUPER")
    plt.plot(h.history["val_Multilabel_Outputs_acc"], "g--", label="VAL MULTI")
    plt.legend()
    plt.show();

# Uncomment to plot
# plot_history()

*losses, cls_acc, superclass_acc, multi_acc = master.evaluate_generator(test_gen, steps=test_steps)
print("Test set performance:")
print("-- Class accuracy:", cls_acc)
print("-- Superclass accuracy:", superclass_acc)
print("-- Multilabel accuracy:", multi_acc)

print("\nRunning an example...")
X, (y1,y2,y3) = next(my_test_gen)
y1_pred, y2_pred, y3_pred = master.predict(X[20].reshape((1,150,150,3)))
plt.imshow(X[20])
plt.title("Predicted class: "+CIFAR100_LABELS_LIST[np.argmax(y1_pred[0])])
plt.show()
