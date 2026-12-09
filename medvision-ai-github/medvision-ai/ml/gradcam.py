import numpy as np
import tensorflow as tf
from ml.preprocess import preprocess

def make_heatmap(model,image):
 # Training architecture nests MobileNetV2; reconstruct a gradient path through its head.
 base=next((l for l in model.layers if isinstance(l,tf.keras.Model) and 'mobilenet' in l.name.lower()),None)
 if base is None: raise ValueError('Expected nested MobileNetV2 feature extractor')
 grad_model=tf.keras.Model(base.inputs,[base.get_layer('out_relu').output,base.output]); x=tf.convert_to_tensor(preprocess(image))
 with tf.GradientTape() as tape:
  conv,features=grad_model(x,training=False); tape.watch(conv)
  z=features
  after=False
  for layer in model.layers:
   if layer is base: after=True; continue
   if after: z=layer(z,training=False)
  score=z[:,0]
  # A negative target explains the NORMAL logit rather than PNEUMONIA.
  score=tf.where(score>=.5,score,1-score)
 grads=tape.gradient(score,conv)
 if grads is None: raise ValueError('No gradients for feature map')
 heat=tf.reduce_sum(conv[0]*tf.reduce_mean(grads,axis=(0,1,2)),axis=-1); heat=tf.maximum(heat,0); heat=heat/(tf.reduce_max(heat)+1e-8); return heat.numpy()
