import pytest

def test_preprocess_shape():
 pytest.importorskip('tensorflow')
 from PIL import Image
 from ml.preprocess import preprocess
 x=preprocess(Image.new('L',(60,70))); assert x.shape==(1,224,224,3); assert float(x.numpy().min())>=-1

def test_gradcam_and_output():
 tf=pytest.importorskip('tensorflow')
 from PIL import Image
 from ml.gradcam import make_heatmap
 base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights=None)
 i=tf.keras.Input((224,224,3)); x=base(i,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); o=tf.keras.layers.Dense(1,activation='sigmoid')(x); m=tf.keras.Model(i,o)
 assert m(tf.zeros((1,224,224,3))).shape==(1,1)
 heat=make_heatmap(m,Image.new('RGB',(100,100),color='gray')); assert len(heat.shape)==2
