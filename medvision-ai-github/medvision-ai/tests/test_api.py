import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.app import main

def test_untrained_and_invalid_upload(tmp_path,monkeypatch):
 monkeypatch.setattr(main,'DB',tmp_path/'test.sqlite'); monkeypatch.setattr(main,'STORE',tmp_path); monkeypatch.setattr(main,'MODEL',tmp_path/'none.keras')
 with TestClient(main.app) as c:
  assert c.get('/api/health').json()=={'status':'ok','model_ready':False}
  assert c.get('/api/history').json()==[]
  assert c.get('/api/history/not-found').status_code==404
  assert c.post('/api/predict',files={'file':('bad.txt',b'not an image','text/plain')}).status_code==400
  assert c.post('/api/predict',files={'file':('bad.png',b'not an image','image/png')}).status_code==400
  b=io.BytesIO();Image.new('RGB',(64,64)).save(b,format='PNG')
  assert c.post('/api/predict',files={'file':('x.png',b.getvalue(),'image/png')}).status_code==503

def test_db_and_pdf(tmp_path,monkeypatch):
 monkeypatch.setattr(main,'DB',tmp_path/'test.sqlite'); monkeypatch.setattr(main,'STORE',tmp_path); monkeypatch.setattr(main,'MODEL',tmp_path/'none.keras')
 with TestClient(main.app) as c:
  p=tmp_path/'x.png';Image.new('RGB',(32,32)).save(p)
  with main.db() as db: db.execute('INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)',('abc','x.png','NORMAL',.8,.2,'2026-01-01','v1',2.0,str(p)))
  assert c.get('/api/history/abc').json()['normal']==.8
  assert c.get('/api/history/abc/image').status_code==200
  assert c.get('/api/history/abc/report').content.startswith(b'%PDF')
  assert c.delete('/api/history/abc').status_code==200
  assert not p.exists()
