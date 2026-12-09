import numpy as np
from PIL import Image, ImageOps

def preprocess(image):
 import tensorflow as tf
 image=ImageOps.exif_transpose(image).convert('RGB')
 x=tf.image.resize(np.asarray(image,dtype=np.float32),[224,224])
 return tf.keras.applications.mobilenet_v2.preprocess_input(x)[None,...]
