import tensorflow as tf
from ml.preprocess import preprocess

def predict(model,image):
 p=float(model(preprocess(image),training=False).numpy().reshape(-1)[0]); return {'NORMAL':1-p,'PNEUMONIA':p}
