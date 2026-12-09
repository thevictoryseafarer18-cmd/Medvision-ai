"""Stratified split of Kaggle training images; original test set remains untouched."""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

def paths(root):
 root=Path(root); train=[]; test=[]
 for target,split in [(train,'train'),(test,'test')]:
  for label,name in enumerate(['NORMAL','PNEUMONIA']):
   target.extend((str(p),label) for p in sorted((root/split/name).glob('*')) if p.suffix.lower() in ('.jpg','.jpeg','.png'))
 if not train or not test or len(set(y for _,y in train))<2 or len(set(y for _,y in test))<2: raise ValueError('Expected train/{NORMAL,PNEUMONIA} and test/{NORMAL,PNEUMONIA} under dataset root')
 tr,va=train_test_split(train,test_size=.2,stratify=[y for _,y in train],random_state=42)
 print('Train / validation / test:',len(tr),len(va),len(test)); print('Class counts:', {name:sum(y==i for _,y in tr) for i,name in enumerate(['NORMAL','PNEUMONIA'])})
 return tr,va,test

def dataset(items,batch=32,training=False):
 p,y=zip(*items); ds=tf.data.Dataset.from_tensor_slices((list(p),list(y)))
 if training: ds=ds.shuffle(len(items),seed=42,reshuffle_each_iteration=True)
 def load(path,label):
  img=tf.io.decode_image(tf.io.read_file(path),channels=3,expand_animations=False); img=tf.image.resize(img,[224,224]); return tf.keras.applications.mobilenet_v2.preprocess_input(img),tf.cast(label,tf.float32)
 return ds.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)
def weights(items):
 y=np.array([v for _,v in items]); w=compute_class_weight('balanced',classes=np.array([0,1]),y=y); return {0:float(w[0]),1:float(w[1])}
