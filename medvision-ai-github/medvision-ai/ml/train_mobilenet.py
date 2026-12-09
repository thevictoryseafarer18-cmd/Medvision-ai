import argparse,json
from pathlib import Path
import tensorflow as tf
from ml.dataset import paths,dataset,weights

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch',type=int,default=32); p.add_argument('--out',default='artifacts'); a=p.parse_args(); out=Path(a.out); out.mkdir(exist_ok=True,parents=True); tf.keras.utils.set_random_seed(42)
 tr,va,_=paths(a.data); base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights='imagenet'); base.trainable=False
 inputs=tf.keras.Input((224,224,3)); x=tf.keras.layers.RandomFlip('horizontal')(inputs); x=tf.keras.layers.RandomRotation(.03)(x); x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dropout(.3)(x); outputs=tf.keras.layers.Dense(1,activation='sigmoid')(x); model=tf.keras.Model(inputs,outputs); model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='binary_crossentropy',metrics=['accuracy'])
 callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(patience=2,factor=.5),tf.keras.callbacks.ModelCheckpoint(str(out/'mobilenet.keras'),save_best_only=True)]
 h=model.fit(dataset(tr,a.batch,True),validation_data=dataset(va,a.batch),epochs=a.epochs,class_weight=weights(tr),callbacks=callbacks); (out/'mobilenet_history.json').write_text(json.dumps(h.history))
if __name__=='__main__': main()
