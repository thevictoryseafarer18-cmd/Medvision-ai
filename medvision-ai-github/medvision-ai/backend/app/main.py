import os, io, json, time, uuid, sqlite3, logging
from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np

ROOT=Path(__file__).resolve().parents[2]; ART=Path(os.getenv('MEDVISION_ARTIFACTS',ROOT/'artifacts')); STORE=Path(os.getenv('MEDVISION_STORAGE',ROOT/'data')); STORE.mkdir(parents=True,exist_ok=True); ART.mkdir(parents=True,exist_ok=True)
DB=STORE/'history.sqlite3'; MODEL=ART/'mobilenet.keras'; log=logging.getLogger('medvision'); model=None; model_error='Model not trained. Follow the training instructions in the README.'
def db():
 c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c
def init():
 with db() as c: c.execute('CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, filename TEXT NOT NULL, label TEXT NOT NULL, normal REAL NOT NULL, pneumonia REAL NOT NULL, created_at TEXT NOT NULL, model_version TEXT NOT NULL, duration_ms REAL NOT NULL, image_path TEXT NOT NULL)')
@asynccontextmanager
async def lifespan(app):
 global model,model_error
 init()
 if MODEL.exists():
  try:
   import tensorflow as tf
   model=tf.keras.models.load_model(MODEL,compile=False); model_error=None
  except Exception as e: model_error=f'Could not load model: {e}'; log.exception('Model loading failed')
 yield
app=FastAPI(title='MedVision AI',version='1.0.0',lifespan=lifespan)
def row(id):
 with db() as c: r=c.execute('SELECT * FROM predictions WHERE id=?',(id,)).fetchone()
 if not r: raise HTTPException(404,'Prediction not found')
 return dict(r)
def public(r): return {k:v for k,v in r.items() if k!='image_path'}
def getmodel():
 if model is None: raise HTTPException(503,model_error)
 return model
@app.get('/api/health')
def health(): return {'status':'ok','model_ready':model is not None}
@app.get('/api/model-info')
def model_info(): return {'name':'MobileNetV2','version':'mobilenet-v1','ready':model is not None,'message':model_error,'input_size':[224,224],'purpose':'Educational research only; not a diagnostic device.'}
@app.get('/api/metrics')
def metrics():
 p=ART/'metrics.json'
 if not p.exists(): return {'available':False,'message':'No evaluation results yet. Train and evaluate the models to populate this page.'}
 try: return {'available':True,**json.loads(p.read_text())}
 except Exception: raise HTTPException(500,'Evaluation artifact could not be read')
@app.get('/api/history')
def history(search:str='',label:str='',order:str='desc'):
 sql='SELECT * FROM predictions WHERE filename LIKE ?'; args=['%'+search+'%']
 if label in ('NORMAL','PNEUMONIA'): sql+=' AND label=?'; args.append(label)
 sql+=' ORDER BY created_at '+('ASC' if order.lower()=='asc' else 'DESC')
 with db() as c: rows=c.execute(sql,args).fetchall()
 return [public(dict(r)) for r in rows]
@app.get('/api/history/{prediction_id}')
def detail(prediction_id:str): return public(row(prediction_id))
@app.delete('/api/history/{prediction_id}')
def delete(prediction_id:str):
 r=row(prediction_id)
 with db() as c: c.execute('DELETE FROM predictions WHERE id=?',(prediction_id,))
 Path(r['image_path']).unlink(missing_ok=True)
 return {'deleted':True}
@app.get('/api/history/{prediction_id}/image')
def image(prediction_id:str):
 p=Path(row(prediction_id)['image_path'])
 if not p.exists(): raise HTTPException(404,'Image not found')
 return StreamingResponse(io.BytesIO(p.read_bytes()),media_type='image/png',headers={'Cache-Control':'no-store'})
@app.post('/api/predict')
async def predict(file:UploadFile=File(...)):
 if file.content_type not in ('image/jpeg','image/png') or Path(file.filename or '').suffix.lower() not in ('.jpg','.jpeg','.png'): raise HTTPException(400,'Only JPEG and PNG images are accepted.')
 raw=await file.read(10*1024*1024+1)
 if len(raw)>10*1024*1024: raise HTTPException(413,'Maximum file size is 10 MB.')
 try:
  im=Image.open(io.BytesIO(raw)); im.verify(); im=Image.open(io.BytesIO(raw)); im=ImageOps.exif_transpose(im).convert('RGB')
  if min(im.size)<32 or max(im.size)>10000: raise ValueError('Invalid dimensions')
 except (UnidentifiedImageError,ValueError,OSError,Image.DecompressionBombError): raise HTTPException(400,'Invalid image or unsupported dimensions.')
 m=getmodel()
 try:
  import tensorflow as tf
  x=tf.image.resize(np.asarray(im,dtype=np.float32),[224,224]); x=tf.keras.applications.mobilenet_v2.preprocess_input(x); start=time.perf_counter(); p=float(np.asarray(m(np.expand_dims(x,0),training=False)).reshape(-1)[0]); duration=(time.perf_counter()-start)*1000
  if not np.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid model output')
 except Exception as e: log.exception('Inference failed'); raise HTTPException(500,'Inference failed. Check model compatibility.') from e
 id=uuid.uuid4().hex; path=STORE/(id+'.png'); im.save(path,'PNG'); r={'id':id,'filename':Path(file.filename).name[:255],'label':'PNEUMONIA' if p>=.5 else 'NORMAL','normal':1-p,'pneumonia':p,'created_at':datetime.now(timezone.utc).isoformat(),'model_version':'mobilenet-v1','duration_ms':round(duration,2),'image_path':str(path)}
 with db() as c: c.execute('INSERT INTO predictions VALUES (:id,:filename,:label,:normal,:pneumonia,:created_at,:model_version,:duration_ms,:image_path)',r)
 return public(r)
class GradRequest(BaseModel): prediction_id:str
@app.post('/api/gradcam')
def gradcam(req:GradRequest):
 r=row(req.prediction_id); m=getmodel()
 try:
  from ml.gradcam import make_heatmap
  import cv2
  im=Image.open(r['image_path']).convert('RGB'); heat=make_heatmap(m,im); heat=cv2.resize(np.uint8(255*heat),im.size); color=cv2.cvtColor(cv2.applyColorMap(heat,cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB); b=io.BytesIO(); Image.fromarray(color).save(b,format='PNG'); b.seek(0); return StreamingResponse(b,media_type='image/png',headers={'Cache-Control':'no-store'})
 except Exception as e: log.exception('Grad-CAM failed'); raise HTTPException(500,'Could not generate Grad-CAM for this model.') from e
@app.get('/api/history/{prediction_id}/report')
def report(prediction_id:str):
 from reportlab.pdfgen import canvas
 r=row(prediction_id); b=io.BytesIO(); c=canvas.Canvas(b); c.setFont('Helvetica-Bold',20); c.drawString(45,800,'MedVision AI · Research report'); c.setFont('Helvetica',11)
 for i,line in enumerate([f"Prediction ID: {r['id']}",f"Image: {r['filename']}",f"Prediction: {r['label']}",f"Normal: {r['normal']*100:.2f}%",f"Pneumonia: {r['pneumonia']*100:.2f}%",f"Timestamp (UTC): {r['created_at']}",f"Model version: {r['model_version']}",f"Inference time: {r['duration_ms']} ms",'Educational research only. Not a diagnosis or clinical decision tool.']): c.drawString(45,760-i*25,line)
 c.save(); b.seek(0); return StreamingResponse(b,media_type='application/pdf',headers={'Content-Disposition':f'attachment; filename="medvision-{prediction_id}.pdf"'})

# Serve the built frontend from the same origin as the API when available.
# Register last so /api and /docs retain precedence; never expose the data directory.
from fastapi.staticfiles import StaticFiles
frontend_dist = ROOT / 'frontend' / 'dist'
if (frontend_dist / 'index.html').is_file():
 app.mount('/', StaticFiles(directory=frontend_dist, html=True), name='frontend')
