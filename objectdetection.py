# Generated from: objectdetection.ipynb
# Converted at: 2026-02-07T14:03:57.295Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import numpy as np
import matplotlib.pyplot as plt
import tensorflow_datasets as tfds
import tensorflow as tf
import os
import PIL
from PIL import ImageDraw,ImageFont

 im_width = 75
 im_height = 75
 use_normalised_datasets = True

from PIL import Image,ImageDraw
def draw_bounding_boxes_on_image_array(image,boxes,color=[],thickness=1,display_str_list=()):
    if len(boxes) == 0:  # no boxes
        return image

    image_pil = Image.fromarray(image)
    rgbimg = Image.new("RGBA", image_pil.size)
    rgbimg.paste(image_pil)
    draw = ImageDraw.Draw(rgbimg)

    boxes = np.array(boxes)
    if boxes.ndim == 1:
        boxes = np.expand_dims(boxes, axis=0)

    num_boxes = boxes.shape[0]

    for i in range(num_boxes):
        ymin, xmin, ymax, xmax = boxes[i]

        # choose color safely
        box_color = color[i % len(color)] if len(color) > 0 else "red"
        draw.rectangle([(xmin, ymin), (xmax, ymax)], outline=box_color, width=thickness)

        # add text only if available
        if i < len(display_str_list):
            draw.text((xmin, ymin - 10), display_str_list[i], fill=box_color)
            
    '''image_pil = Image.fromarray(image)
    rgbimg = Image.new("RGBA",image_pil.size)
    rgbimg.paste(image_pil)
    draw_bounding_boxes_on_image(image,boxes,color=[],thickness=1,display_str_list=())'''
    return np.array(rgbimg)

def draw_bounding_boxes_on_image(image,boxes,color=[],thickness=1,display_str_list=()):
    boxes_shape = boxes.shape
    if not boxes_shape:
        return
    if len(boxes_shape) != 2 or boxes_shape[1] !=4:
        raise ValueError('Input must be of size[N,4]')
    for i in range(boxes_shape[0]):
         draw_bounding_boxes_on_image(image,boxes[i,1],boxes[i,1],boxes[i,1],boxes[i,1],color[i],
                                      thickness,display_str_list[i])

def draw_bounding_box_on_image(image,ymin,ymax,xmin,xmax,
                               color='red',thickness=1,display_str_list= None,use_normalised_coordinates=True):
    draw = Pil.ImageDraw.Draw(image)
    im_width,im_height = image.size
    if use_normalised_coordinates:
        (left,right,top,bottom)=(xmin * im_width, xmax * im_width,
                                 ymin * im_height, ymax * im_height)
    else:
        (left,right,top,bottom)=(xmax,xmin,ymax,ymin)

    draw.line([(left,top),(left,bottom),(right,bottom),
               (right,top),(left,top)],width=thickness,fill=color)

def dataset_to_numpy_util(training_dataset,validation_dataset,N):
    batch_train_ds = training_dataset.unbatch().batch(N)

    if tf.executing_eagerly():
        for validation_digits,(validation_labels,validation_bboxes) in validation_dataset:
            validation_digits= validation_digits.numpy()
            validation_labels= validation_labels.numpy()
            validation_bboxes= validation_bboxes.numpy()
            break
        for training_digits,(training_labels,training_bboxes) in training_dataset:
            training_digits= training_digits.numpy()
            training_labels= training_labels.numpy()
            training_bboxes= training_bboxes.numpy()
            break

    if validation_labels.ndim > 1:
       validation_labels= np.argmax(validation_labels,axis=1)
    if training_labels.ndim > 1:
       training_labels= np.argmax(training_labels,axis=1)
    return (training_digits,training_labels,training_bboxes,
            validation_digits,validation_labels,validation_bboxes)

MATPLOT_FONT_DIR= os.path.join(os.path.dirname(plt.__file__),"mpl-data/font/ttf")
def create_digits_from_local_fonts(n):
    font_labels =[]
    img = PIL.Image.new('LA',(75*n,75),color=(0,255))
    font1 = PIL.ImageFont.truetype(os.path.join(MATPLOTLIB_FONT_DIR,'DejaVuSansMono-Oblique.ttf'),25)
    font2 = PIL.ImageFont.truetype(os.path.join(MATPLOTLIB_FONT_DIR, 'STIXGeneral.ttf'), 25)
    d = PIL.ImageDraw.Draw(img)
    for i in range(n):
        font_labels.append(i%10)
        d.text((7+i*75,0 if i<10 else -4),str(i%10),fill=(255,255),font=font1 if i<10 else font2)
    font_digits= np.array(img.getdata(),np.float32)[:,0]/255.0
    font_digits = np.reshape(np.stack(np.split(np.reshape(font_digits, [75, 75*n]), n, axis=1), axis=0), [n, 75, 75])
    return font_digits,font_labels

def display_digits_with_boxes(digits, predictions, labels, 
                              pred_bboxes=None, bboxes=None, iou=None, title=""):

    n = 10
    num_samples = len(predictions)
    indexes = np.random.choice(num_samples, size=n, replace=False)

    n_digits = digits[indexes]
    n_predictions = predictions[indexes]
    n_labels = labels[indexes]

    # Handle optional inputs
    n_iou = iou[indexes] if iou is not None and len(iou) > 0 else None
    n_pred_bboxes = pred_bboxes[indexes] if pred_bboxes is not None and len(pred_bboxes) > 0 else None
    n_bboxes = bboxes[indexes] if bboxes is not None and len(bboxes) > 0 else None

    # Normalize image
    n_digits = n_digits * 255.0
    n_digits = n_digits.reshape(n, 75, 75)

    fig = plt.figure(figsize=(20, 4))
    plt.suptitle(title, fontsize=16)
    
    for i in range(n):
        ax = fig.add_subplot(1, 10, i + 1)
        ax.set_xticks([])
        ax.set_yticks([])

        # Prepare bounding boxes to draw
        bboxes_to_plot = []
        colors = []
        labels_to_draw = []

        if n_bboxes is not None:
            bboxes_to_plot.append(n_bboxes[i])
            colors.append('green')
            labels_to_draw.append("True")

        if n_pred_bboxes is not None:
            bboxes_to_plot.append(n_pred_bboxes[i])
            colors.append('red')
            labels_to_draw.append("Pred")

        # Draw image with boxes
        img_to_draw = draw_bounding_boxes_on_image_array(
            image=n_digits[i],
            boxes=np.asarray(bboxes_to_plot),
            color=colors,
            display_str_list=labels_to_draw
        )

        ax.imshow(img_to_draw)
        ax.set_xlabel(str(n_predictions[i]))

        # Highlight incorrect predictions
        if n_predictions[i] != n_labels[i]:
            ax.xaxis.label.set_color('red')

        # Show IOU if available
        if n_iou is not None:
            iou_value = n_iou[i][0]
            color = "black" if iou_value >= 0.5 else "red"
            ax.text(0.05, -0.15, f"IOU: {iou_value:.2f}", color=color, transform=ax.transAxes)

    plt.tight_layout()
    plt.show()

def plot_metrics(metric_name,title):
    plt.title(title)
    plt.plot(history.history[metric_name],color='blue',label=metric_name)
    plt.plot(history.history['val_'+ metric_name],color='green',label='val'+ metric_name)

# LOADING AND PREPROCESSING IN THE DATASET 


def read_image_tfds(image,label):
    ymax= 0
    xmin= tf.random.uniform((),0,48,dtype=tf.int32)
    ymin= tf.random.uniform((),0,48,dtype=tf.int32)
    image= tf.reshape(image,(28,28,1))
    image= tf.image.pad_to_bounding_box(image,ymin,xmin,75,75)
    image= tf.cast(image,tf.float32)/255.0
    xmin= tf.cast(xmin,tf.float32)
    ymin= tf.cast(ymin,tf.float32)

    xmax=(xmin + 28)/75
    ymax=(ymin + 28)/75
    xmin=xmin/75
    ymin=ymin/75

    return image,(tf.one_hot(label,10),[xmin,ymin,xmax,ymax])

def get_training_dataset():

    with strategy.scope():
        dataset= tfds.load("mnist",split="train",as_supervised=True,try_gcs=True)
        dataset= dataset.map(read_image_tfds, num_parallel_calls=16)
        dataset= dataset.shuffle(5000,reshuffle_each_iteration=True)
        dataset= dataset.repeat()
        dataset= dataset.batch(BATCH_SIZE,drop_remainder=True)
        dataset= dataset.prefetch(-1)
    return dataset

def get_validation_dataset():

    with strategy.scope():
        dataset= tfds.load("mnist",split="train",as_supervised=True,try_gcs=True)
        dataset = dataset.map(read_image_tfds, num_parallel_calls=16)
        dataset = dataset.batch(10000, drop_remainder=True)
        dataset= dataset.repeat()
    return dataset

strategy= tf.distribute.MirroredStrategy()
BATCH_SIZE= 32
with strategy.scope():
    training_dataset= get_training_dataset()
    validation_dataset= get_validation_dataset()

(training_digits, training_labels, training_bboxes,
 validation_digits, validation_labels, validation_bboxes)= dataset_to_numpy_util(training_dataset, validation_dataset,10)

# VISUALISE DATA


display_digits_with_boxes(training_digits,training_labels,
                          training_labels, np.array([]),training_bboxes,
                          np.array([]),"Training Digits & Labels")

display_digits_with_boxes( validation_digits,validation_labels,
                          validation_labels, np.array([]),validation_bboxes,
  
                        np.array([]),"Validation Digits & Labels")

# DEFINE THE NETWORK 


def feature_extractor(inputs):
    x= tf.keras.layers.Conv2D(16,activation='relu',kernel_size=3,input_shape=(75,75 ,1))(inputs)
    x= tf.keras.layers.AveragePooling2D((2,2))(x)

    x= tf.keras.layers.Conv2D(32,activation='relu',kernel_size=3)(x)
    x= tf.keras.layers.AveragePooling2D((2,2))(x)

    x= tf.keras.layers.Conv2D(64,activation='relu',kernel_size=3)(x)
    x= tf.keras.layers.AveragePooling2((2,2))(x)

    return x

def dense_layers(inputs):
    x= tf.keras.layers.Flatten()(inputs)
    x= tf.keras.layers.Dense(128,activation='relu')(x)
    return x

def classifier(inputs):
    classification_output= tf.keras.layers.Dense(10,activation="softmax",name="classification")(inputs)
    return classification_output

def bounding_box_regression(inputs):
    bounding_box_regression_output= tf.keras.layers.Dense(4,name="bounding_box")(inputs)
    return bounding_box_regression_output

def final_model(inputs):
    feature_cnn= feature_extractor(inputs)
    dense_output= dense_layers(feature_cnn)

    classification_output= classifier(dense_output)
    bounding_output= bounding_box_regression(dense_output)

    model= tf.keras.Model(inputs= inputs,output= [classification_output, bounding_box_output])

    return model

def define_and_compile_model(inputs):
    x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu')(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    
    classification_output = tf.keras.layers.Dense(10, activation='softmax', name='classification')(x)
    bounding_box_output = tf.keras.layers.Dense(4, name='bounding_box')(x)

    model = tf.keras.Model(inputs=inputs, outputs=[classification_output, bounding_box_output])
    
    model.compile(
        optimizer='adam',
        loss={
            'classification': 'categorical_crossentropy',
            'bounding_box': 'mse'
        },
        metrics={
            'classification': 'accuracy',
            'bounding_box': 'mse'
        }
    )
    
    return model


with strategy.scope():
    inputs = tf.keras.layers.Input(shape=(75,75,1))
    model= define_and_compile_model(inputs)

model.summary()

# TRAIN AND VALIDATE THE MODEL 


EPOCHS = 20 
steps_per_epoch = 60000 // BATCH_SIZE

history = model.fit(training_dataset, steps_per_epoch=steps_per_epoch,
                   validation_data=validation_dataset, validation_steps=1, epochs=EPOCHS)

loss, classification_loss, bounding_box_loss, classification_acc, bounding_box_mse = model.evaluate(validation_dataset, steps=1)
print("\n--------------------------\n")
print("Validation Accuracy:", classification_acc)
print("\n--------------------------\n")

plot_metrics("bounding_box_mse","Bounding Box MSE")

# # Assistant
# This error occurs because there's a mismatch between the structure of your model's output and the expected structure of your validation data.
# 
# The error message indicates that your model is outputting a single tensor (`y_pred: *`), but your validation data is expecting a tuple of two tensors (`y_true: ('*', '*')`). This typically happens in multi-output models when there's a discrepancy between how the model is defined and how the data is structured.
# 
# Would you like me to provide the corrected code?


# # User
# yes


plot_metrics("classification_accuracy","Classification Accuracy")

plot_metrics("classification_loss","classification")

def intersection_over_union(pred_box,true_box):
    xmin_pred, ymin_pred, xmax_pred, ymax_pred= np.split(pred_box,4,axis=1)
    xmin_true, ymin_true, xmax_true, ymax_true= np.split(true_box,4,axis=1)

    smoothing_factor= 1e-10

    xmin_overlap= np.maximum(xmin_pred, xmin_true)
    xmax_overlap= np.minimum(xmax_pred, xmax_true)
    ymin_overlap= np.maximum(ymin_pred, ymin_true)
    ymax_overlap= np.minimum(ymax_pred, ymax_true)

    pred_box_area= (xmax_pred - xmin_pred)*(ymax_pred - ymin_pred)
    true_box_area= (xmax_true - xmin_true)*(ymax_true - ymin_true)

    overlap_area= np.maximum((xmax_overlap - xmin_overlap),0)* np.maximum((ymax_overlap - ymin_overlap),0)
    union_area= (pred_box_area + true_box_area) - overlap_area

    iou= (overlap_area+smoothing_factor)/(union_area + smoothing_factor)

    return iou

prediction= model.predict(validation_digits,batch_size=64)

predicted_labels= np.argmax(prediction[0],axis=1)

prediction_bboxes= prediction[1]

iou= intersection_over_union(prediction_bboxes,validation_bboxes)

iou_threshold=0.6

display_digits_with_boxes(validation_digits,predicted_labels, validation_labels,
                          prediction_bboxes,validation_bboxes,iou,"True and Pred values")