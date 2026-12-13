"""Фото визиток. Зависимости: numpy, opencv-python."""
import argparse
import json
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
# Центр свободного участка и ширина визитки на уменьшенной копии 400 × 260.
AREAS = {
    'marble_flatlay': (192, 154, 143),
    'marble_office_materials': (193, 78, 162),
    'white_stationery': (138, 106, 192),
    'marble_stationery_phone': (251, 144, 106),
    'wood_classic_workspace': (346, 224, 74),
}
PAPER = np.float32([[159,154],[453,254],[380,441],[86,335]])

def read(path):
    img = cv.imread(str(path))
    if img is None:
        raise ValueError(path)
    return img

def desk(bg, name, r):
    # Вырезаем участок стола вокруг свободного места.
    h,w = bg.shape[:2]
    x,y,size = AREAS[name]
    x,y = x*w/400,y*h/260
    size *= w/400 * r.uniform(.81,1)
    angle = r.uniform(-14,14) if r.random()>.15 else 0
    if name=='wood_classic_workspace':
        angle *= .38
    tilt = r.uniform(-.01,.01) if angle else 0
    pts = np.float32([[-1+tilt,-.60],[1-tilt,-.60],[1+tilt,.60],[-1-tilt,.60]])
    rotation = cv.getRotationMatrix2D((0,0),angle,size/2)[:,:2]
    pts = pts @ rotation.T + [x,y]
    # Случайные масштаб и смещение, с запасом вокруг всех углов.
    width = min(size/r.uniform(.43,.76), w, h*1.5)
    crop = np.array([width,width/1.5])
    lo = np.maximum(0,pts.max(0)-crop*.96)
    hi = np.minimum([w,h]-crop,pts.min(0)-crop*.04)
    origin = np.clip([x,y]-crop*[r.uniform(.35,.65),r.uniform(.35,.65)],lo,hi)
    scale = 900/width
    m = np.column_stack((np.eye(2),-origin))*scale
    scene = cv.warpAffine(bg,m,(900,600),borderMode=cv.BORDER_REPLICATE)
    corners = (pts-origin)*scale
    if r.random()<.5:
        scene = cv.flip(scene,1)
        corners[:,0] = 899-corners[:,0]
        corners = corners[[1,0,3,2]]
    return scene,np.float32(corners)

def render(path, bg, name, out, seed):
    r = random.Random(seed)
    card = read(path)
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if name=='paper':
        # Отражаем только чистую бумагу до нанесения текста.
        scene,pts = bg,PAPER.copy()
        if r.random()<.5:
            scene = cv.flip(bg,1)
            pts[:,0] = bg.shape[1]-1-pts[:,0]
            pts = pts[[1,0,3,2]]
    else:
        scene,pts = desk(bg,name,r)
    h,w = scene.shape[:2]
    ch,cw = card.shape[:2]
    src = np.float32([[0,0],[cw,0],[cw,ch],[0,ch]])
    M = cv.getPerspectiveTransform(src,pts)
    def warp(img):
        return cv.warpPerspective(img,M,(w,h))
    if name=='paper':
        ink = warp(cv.GaussianBlur(255-card,(9,9),1.45))
        ink = cv.GaussianBlur(ink,(3,3),.52).astype(np.float32)/255
        photo = scene*(1-.955*ink)+9*ink
    else:
        # Тень под бумагой, мягкий градиент освещения и сглаживание печати.
        mask = warp(np.full((ch,cw),255,np.uint8))
        shade = np.roll(mask,(r.randint(2,5),r.randint(-4,4)),(0,1))
        shade = cv.GaussianBlur(shade,(21,21),5)
        shadow = cv.multiply(scene,cv.cvtColor(255-shade//3,cv.COLOR_GRAY2BGR),scale=1/255)
        print_img = warp(cv.GaussianBlur(card,(5,5),.85))
        light = np.linspace(r.uniform(.91,.99),r.uniform(.79,.94),w,dtype=np.float32)
        photo = shadow*(1-mask[:,:,None].astype(np.float32)/255)+print_img*light[None,:,None]
    photo = cv.convertScaleAbs(photo,alpha=r.uniform(.92,1.04),beta=r.uniform(0,6))
    photo = cv.GaussianBlur(photo,(3,3),r.uniform(.35,.62))
    # Переносим рамки полей в ту же систему координат, что и углы карточки.
    for field in meta['fields'].values():
        x,y,u,v = field.pop('bbox')
        rect = np.float32([[[x,y],[u,y],[u,v],[x,v]]])
        field['polygon'] = cv.perspectiveTransform(rect,M)[0].tolist()
    meta.update(source=path.name,background=name+'.jpg',width=w,height=h,corners=pts.tolist())
    base = out/path.stem
    if not cv.imwrite(str(base.with_suffix('.jpg')),photo,[cv.IMWRITE_JPEG_QUALITY,r.randint(92,98)]):
        raise IOError(base)
    base.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--count',type=int)
    parser.add_argument('--out',type=Path,default=ROOT/'photos')
    parser.add_argument('--mode',choices=['both','desk','paper'],default='both')
    args = parser.parse_args()
    files = sorted((ROOT/'cards').glob('*.png'))[:args.count]
    if not files:
        raise ValueError('Нет PNG в cards')
    args.out.mkdir(parents=True,exist_ok=False)
    r = random.Random(args.seed)
    n = len(files)
    papers = {'both':round(.1*n),'paper':n,'desk':0}[args.mode]
    names = ['paper']*papers + [list(AREAS)[i%len(AREAS)] for i in range(n-papers)]
    r.shuffle(names)
    backgrounds = {k:read(ROOT/'backgrounds'/(k+'.jpg')) for k in set(names)}
    def run(i):
        render(files[i],backgrounds[names[i]],names[i],args.out,args.seed+i)
    cv.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(run,range(n)),1):
            if i%250==0 or i==n:
                print(i,'/',n,flush=True)

if __name__=='__main__':
    main()
