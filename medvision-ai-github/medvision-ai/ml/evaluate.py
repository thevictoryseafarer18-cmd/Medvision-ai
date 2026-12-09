import argparse,json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,confusion_matrix,classification_report
from ml.dataset import paths,dataset

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='artifacts'); p.add_argument('--batch',type=int,default=32); a=p.parse_args(); out=Path(a.out); _,_,test=paths(a.data); y=np.array([v for _,v in test]); results={}
 for name in ['cnn','mobilenet']:
  path=out/(name+'.keras')
  if not path.exists(): continue
  m=tf.keras.models.load_model(path,compile=False); prob=m.predict(dataset(test,a.batch),verbose=1).reshape(-1); pred=(prob>=.5).astype(int); cm=confusion_matrix(y,pred,labels=[0,1]); fpr,tpr,_=roc_curve(y,prob); hist=out/(name+'_history.json')
  results[name]={'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'specificity':float(cm[0,0]/max(1,cm[0].sum())),'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,prob),'confusion_matrix':cm.tolist(),'roc':[{'fpr':float(x),'tpr':float(z)} for x,z in zip(fpr,tpr)],'classification_report':classification_report(y,pred,target_names=['NORMAL','PNEUMONIA'],output_dict=True,zero_division=0),'history':json.loads(hist.read_text()) if hist.exists() else {},'test_size':len(test)}
 if not results: raise SystemExit('No models found. Train first.')
 (out/'metrics.json').write_text(json.dumps({'models':results},indent=2)); print('Saved',out/'metrics.json')
if __name__=='__main__': main()
