"""Фото визиток. Зависимости: numpy, opencv-python."""
import argparse
import csv
import json
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
# Свободные зоны на миниатюре 240 × 144: слева, сверху, справа, снизу.
AREAS = {
    'marble_flatlay': (77, 65, 160, 117),
    'marble_office_materials': (22, 7, 205, 72),
    'white_stationery': (12, 12, 142, 91),
    'marble_stationery_phone': (114, 53, 185, 111),
    'wood_classic_workspace': (181, 115, 235, 141),
}
tables = ROOT / 'backgrounds' / 'tables.csv'
if tables.exists():
    with tables.open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            name = Path(row['file']).stem
            AREAS[name] = tuple(int(row[k]) for k in ('left','top','right','bottom'))

PAPER = np.float32([[159,154],[453,254],[380,441],[86,335]])

def read(path):
    img = cv.imread(str(path))
    if img is None:
        raise ValueError(path)
    return img

def desk(bg, name, r, close_prob=.30):
    width, height = 900, 600
    close = r.random() < close_prob
    if close:
        fraction = r.uniform(.80, .94)
    elif r.random() < .28:
        fraction = r.uniform(.30, .48)
    else:
        fraction = r.uniform(.48, .80)

    # Вписываем повёрнутую визитку в кадр, сохраняя поля минимум 2%.
    frame = np.array([width, height])
    for attempt in range(25):
        angle = r.uniform(-25,25) if r.random() > .15 else 0
        ratio = r.choice([1.67, 1.67, 1.8, 1.55])
        tilt = r.uniform(-.065,.065)
        if attempt == 24:
            angle, tilt, ratio = 0, 0, 1.67
        a, b = 1-tilt, 1+tilt
        shape = np.array([[-a,-1/ratio],[a,-1/ratio],[b,1/ratio],[-b,1/ratio]])
        rotation = cv.getRotationMatrix2D((0,0),angle,1)[:,:2]
        pts = shape @ rotation.T
        pts -= pts.min(axis=0)
        pts *= width*fraction/pts[:,0].max()
        size = pts.max(axis=0)
        if size[1] <= .96*height:
            break

    # Положение в кадре выбирается независимо от фона.
    free = frame - size - .04*frame
    offset = .02*frame + free * [r.random(),r.random()]
    pts += offset

    # Подбираем участок фона, чтобы под всей визиткой был свободный стол.
    h,w = bg.shape[:2]
    left,top,right,bottom = np.array(AREAS[name])*[w/240,h/144,w/240,h/144]
    low,high = np.array([left,top]),np.array([right,bottom])
    scale = min(w/width, h/height, np.min((high-low)/size))
    scale *= r.uniform(.70,.99)
    crop = frame*scale
    # Если зона у края, сдвигаем кадр, не обрезая карточку.
    lo = np.maximum(low, offset*scale)
    hi = np.minimum(high-size*scale, [w,h]-(frame-offset)*scale)
    start = np.clip(lo+(hi-lo)*[r.random(),r.random()],low,high-size*scale)
    origin = np.clip(start-offset*scale,0,[w,h]-crop)
    pts += (start-origin)/scale-offset
    matrix = np.column_stack((np.eye(2),-origin))/scale
    scene = cv.warpAffine(bg,matrix,(width,height),borderMode=cv.BORDER_REPLICATE)
    if r.random()<.5:
        scene = cv.flip(scene,1)
        pts[:,0] = width-1-pts[:,0]
        pts = pts[[1,0,3,2]]
    return scene,np.float32(pts)

def cast_shadow(photo, pts, r):
    # Тень от объекта вне кадра. Маска проходит и по столу, и по бумаге.
    h,w = photo.shape[:2]
    angle = r.uniform(0, 2*np.pi)
    dx,dy = np.cos(angle),np.sin(angle)
    x,y = pts.mean(axis=0)
    # Расстояние вдоль нормали к границе тени, в долях размера визитки.
    span = np.ptp(pts @ [dx,dy])
    yy,xx = np.ogrid[:h,:w]
    dist = ((xx-x)*dx + (yy-y)*dy)/span
    kind = r.choice(['edge','band','blinds'])
    if kind == 'edge':
        mask = dist > r.uniform(-.08,.24)
    elif kind == 'band':
        mask = abs(dist-r.uniform(-.25,.25)) < r.uniform(.08,.18)
    else:
        step = r.uniform(.19,.36)
        mask = (dist+r.random()) % step < step*r.uniform(.28,.50)

    # Размываем уменьшенную маску, чтобы смягчить границу тени.
    small = cv.resize(mask.astype(np.float32), (w//4,h//4), interpolation=cv.INTER_AREA)
    sigma = span*r.uniform(.01,.035 if kind=='blinds' else .065)
    soft = cv.GaussianBlur(small,(0,0),max(.5,sigma/4))
    alpha = r.uniform(.18,.44)
    strength = cv.resize(soft,(w,h))*alpha
    photo *= 1-strength[:,:,None]*np.float32([.91,.97,1])
    return dict(kind=kind, opacity=round(alpha,4), blur_px=round(sigma,2))

def render(path, bg, name, out, seed, shadow_prob=.35, close_prob=.30):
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
        scene,pts = desk(bg,name,r,close_prob)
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
    # Отдельный генератор сохраняет ту же геометрию при сравнении с тенями и без.
    light_rng = random.Random(seed+10000000)
    meta['cast_shadow'] = None
    if light_rng.random() < shadow_prob:
        meta['cast_shadow'] = cast_shadow(photo,pts,light_rng)
    photo = cv.convertScaleAbs(photo,alpha=r.uniform(.92,1.04),beta=r.uniform(0,6))
    photo = cv.GaussianBlur(photo,(3,3),r.uniform(.35,.62))
    # Переносим рамки полей в ту же систему координат, что и углы карточки.
    for field in meta['fields'].values():
        x,y,u,v = field.pop('bbox')
        rect = np.float32([[[x,y],[u,y],[u,v],[x,v]]])
        field['polygon'] = cv.perspectiveTransform(rect,M)[0].tolist()
    meta['frame_width_fraction'] = round(float(np.ptp(pts[:,0]))/w, 5)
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
    parser.add_argument('--cards',type=Path,default=ROOT/'cards')
    parser.add_argument('--shadow-prob',type=float,default=.35,help='Вероятность падающей тени (0..1)')
    parser.add_argument('--close-prob',type=float,default=.30,help='Вероятность крупного плана для стола (0..1)')
    args = parser.parse_args()
    if not 0 <= args.close_prob <= 1:
        parser.error('--close-prob должен быть от 0 до 1')
    if not 0 <= args.shadow_prob <= 1:
        parser.error('--shadow-prob должен быть от 0 до 1')
    files = sorted(args.cards.glob('*.png'))[:args.count]
    if not files:
        raise ValueError(f'Нет PNG в {args.cards}')

    r = random.Random(args.seed)
    n = len(files)
    papers = {'both':round(.1*n),'paper':n,'desk':0}[args.mode]
    desks = list(AREAS)
    r.shuffle(desks)
    names = ['paper']*papers + [desks[i%len(desks)] for i in range(n-papers)]
    r.shuffle(names)
    backgrounds = {k:read(ROOT/'backgrounds'/(k+'.jpg')) for k in set(names)}
    args.out.mkdir(parents=True,exist_ok=False)
    def run(i):
        render(files[i],backgrounds[names[i]],names[i],args.out,args.seed+i,args.shadow_prob,args.close_prob)
    cv.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(run,range(n)),1):
            if i%250==0 or i==n:
                print(i,'/',n,flush=True)

if __name__=='__main__':
    main()
