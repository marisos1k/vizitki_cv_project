"""Генератор визиток. Запуск: python cards.py --count 24 --seed 42"""
import argparse
import json
import random
from pathlib import Path
from math import sin, cos, pi
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

# Каждый шаблон задаёт три блока: компания, имя с должностью, контакты.
# В блоке указаны левый край, центр по высоте, ширина, выравнивание (l/c/r).
LAYOUTS = [
    ((65,120,680,'l'), (65,345,920,'l'), (65,590,700,'l')),
    ((60,380,355,'c'), (520,215,680,'l'), (520,515,660,'l')),
    ((60,110,1140,'c'), (80,335,1100,'c'), (160,590,940,'c')),
    ((670,100,510,'r'), (500,305,670,'r'), (470,590,700,'r')),
    ((55,102,1150,'l'), (60,452,570,'l'), (690,456,520,'l')),
    ((790,575,410,'c'), (70,160,675,'l'), (70,510,660,'l')),
    ((90,620,1080,'c'), (90,150,1080,'c'), (150,378,960,'c')),
    ((75,128,510,'l'), (65,525,490,'l'), (660,365,520,'r')),
    ((100,150,1060,'c'), (100,341,1060,'c'), (100,550,1060,'c')),
    ((60,624,570,'l'), (60,170,1130,'l'), (650,563,545,'r')),
    ((570,110,610,'l'), (570,323,615,'l'), (570,575,620,'l')),
    ((50,100,540,'l'), (555,586,640,'r'), (50,316,570,'l')),
    ((75,382,440,'c'), (610,245,575,'c'), (610,507,575,'c')),
    ((55,90,1150,'r'), (70,350,1120,'c'), (70,600,650,'l')),
    ((770,144,435,'c'), (50,535,620,'l'), (715,515,500,'c')),
    ((60,668,1120,'r'), (68,167,660,'l'), (68,428,660,'l')),
    ((370,92,820,'r'), (367,324,820,'r'), (370,570,820,'r')),
    ((50,121,530,'c'), (620,124,590,'r'), (300,494,665,'c')),
    ((65,111,450,'l'), (72,359,1100,'l'), (647,587,550,'r')),
    ((65,366,465,'c'), (614,145,580,'r'), (614,563,580,'r')),
    ((70,110,1120,'c'), (246,600,768,'c'), (280,343,700,'c')),
    ((58,650,435,'l'), (59,201,485,'l'), (669,392,533,'l')),
    ((620,642,565,'r'), (75,137,1090,'r'), (73,436,590,'l')),
    ((365,146,810,'l'), (363,354,810,'l'), (365,565,810,'l')),
]

# Цвет бумаги, цвет печати, акцент
PALETTES = [
    ('fff8ea','321e23','ea5534'), ('eff5ff','122342','4276ea'),
    ('f9f5ee','123c36','61b695'), ('faf1f8','431941','e688ae'),
    ('152642','fff7e2','e9ae55'), ('193633','ecfff5','a5d978'),
    ('342149','fff3f0','ea8d74'), ('222428','f5f4ec','e8cb43'),
    ('ffffff','232325','ed483b'), ('ffebc5','412516','ce6330'),
    ('e5f7f6','053946','22a6b0'), ('f2edfc','302045','9873e6'),
]
FONTS = [('arial','arialbd'), ('georgia','georgiab'), ('calibri','calibrib'),
         ('trebuc','trebucbd'), ('verdana','verdanab'), ('segoeui','segoeuib'),
         ('tahoma','tahomabd')]

NAMES = [
    ('Анна', 'Белова'), ('Илья', 'Соколов'), ('Дарья', 'Орлова'),
    ('Роман', 'Левин'), ('Кира', 'Волкова'), ('Марк', 'Фомин'),
    ('Ольга', 'Власова'), ('Тимур', 'Морозов'), ('Вера', 'Романова'),
    ('Александр', 'Смирнов'), ('Екатерина', 'Николаева'),
    ('Михаил', 'Кузнецов'), ('София', 'Попова'), ('Артём', 'Васильев'),
    ('Полина', 'Петрова'), ('Никита', 'Соловьёв'), ('Алиса', 'Козлова'),
    ('Дмитрий', 'Павлов'), ('Мария', 'Семёнова'), ('Максим', 'Голубев'),
    ('Ева', 'Виноградова'), ('Иван', 'Богданов'), ('Виктория', 'Воробьёва'),
    ('Лев', 'Фёдоров'), ('Анастасия', 'Михайлова'), ('Глеб', 'Беляев'),
    ('Ксения', 'Тарасова'), ('Егор', 'Белов'), ('Валерия', 'Комарова'),
    ('Степан', 'Киселёв'), ('Марина', 'Алексеева'), ('Павел', 'Егоров'), ('Юлия', 'Никитина'),
    ('Сергей', 'Захаров'), ('Алина', 'Мельникова'), ('Андрей', 'Ершов'),
    ('Татьяна', 'Куликова'), ('Владислав', 'Лукин'), ('Дарья', 'Сорокина'),
    ('Константин', 'Гусев'), ('Наталья', 'Лебедева'), ('Денис', 'Крылов'),
    ('Арина', 'Жукова'), ('Николай', 'Савельев'), ('Елена', 'Осипова'),
    ('Фёдор', 'Прохоров'), ('Мария', 'Филиппова'), ('Алексей', 'Шестаков'),
    ('Софья', 'Архипова'), ('Виктор', 'Трофимов'), ('Инна', 'Моисеева'),
    ('Борис', 'Лаврентьев'), ('Людмила', 'Симонова'), ('Артур', 'Гордеев'),
    ('Надежда', 'Кузьмина'), ('Георгий', 'Афанасьев'), ('Валентина', 'Панова'),
    ('Олег', 'Григорьев'), ('Диана', 'Ефимова'), ('Пётр', 'Матвеев'),
    ('Лариса', 'Дмитриева'), ('Руслан', 'Антонов'), ('Жанна', 'Ковалёва'),
    ('Савелий', 'Сергеев'), ('Тамара', 'Родионова'), ('Ярослав', 'Ильин'),
    ('Елизавета', 'Громова'), ('Матвей', 'Тихонов'), ('Оксана', 'Кудрявцева'),
    ('Вадим', 'Сафонов'), ('Регина', 'Блинова'), ('Станислав', 'Баранов'),
    ('Милана', 'Логинова'), ('Трофим', 'Калинин'), ('Зоя', 'Субботина'),
    ('Эдуард', 'Новиков'), ('Нелли', 'Фомина'), ('Григорий', 'Щербаков'),
    ('Ангелина', 'Маслова'), ('Леонид', 'Исаев'), ('Вероника', 'Кузнецова'),
    ('Ростислав', 'Дорофеев'), ('Эльвира', 'Степанова'), ('Семён', 'Овчинников'),
    ('Карина', 'Селезнёва'), ('Валентин', 'Пономарёв'), ('Юлиана', 'Емельянова'),
    ('Кирилл', 'Дьяков'), ('Мирослава', 'Соболева'), ('Данила', 'Рябов'),
    ('Агата', 'Чернова'), ('Всеволод', 'Ситников'), ('Лилия', 'Яковлева'),
    ('Игнат', 'Поздняков'), ('Аделина', 'Бирюкова'), ('Захар', 'Устинов'),
    ('Эмилия', 'Горшкова'), ('Тихон', 'Данилов'), ('Яна', 'Леонова'),
    ('Родион', 'Веретенников')]

BRANDS = [
    ('Контур', 'kontur'), ('Форма', 'forma'), ('Север', 'sever'),
    ('Орбита', 'orbita'), ('Линия', 'line'), ('Маяк', 'mayak'),
    ('Параллель', 'parallel'), ('Искра', 'iskra'), ('Пик', 'peak'),
    ('Вектор', 'vector'), ('Горизонт', 'gorizont'), ('Импульс', 'impuls'),
    ('Каскад', 'kaskad'), ('Меридиан', 'meridian'), ('Ориентир', 'orientir'),
    ('Прогресс', 'progress'), ('Ритм', 'ritm'), ('Спектр', 'spektr'),

    ('Атлас', 'atlas'), ('Базис', 'bazis'), ('Вертикаль', 'vertikal'),
    ('Гарант', 'garant'), ('Дельта', 'delta'), ('Единство', 'edinstvo'),
    ('Зенит', 'zenit'), ('Идея', 'ideya'), ('Квант', 'kvant'),
    ('Луч', 'luch'), ('Модуль', 'modul'), ('Навигатор', 'navigator'),
    ('Образ', 'obraz'), ('Панорама', 'panorama'), ('Радиус', 'radius'),
    ('Синтез', 'sintez'), ('Тандем', 'tandem'), ('Узел', 'uzel'),
    ('Факел', 'fakel'), ('Центр', 'centr'), ('Штрих', 'shtrih'),
    ('Элемент', 'element'), ('Юпитер', 'yupiter'), ('Ядро', 'yadro'),
    ('Азимут', 'azimut'), ('Бриз', 'briz'), ('Волна', 'volna'),
    ('Гамма', 'gamma'), ('Драйв', 'draiv'), ('Ель', 'el'),
    ('Жемчуг', 'zhemchug'), ('Заря', 'zarya'), ('Ирис', 'iris'),
    ('Кедр', 'kedr'), ('Лагуна', 'laguna'), ('Метеор', 'meteor'),
    ('Нова', 'nova'), ('Оазис', 'oazis'), ('Пульс', 'puls'),
    ('Резонанс', 'rezonans'), ('Сигнал', 'signal'), ('Траектория', 'traektoriya'),
    ('Ультра', 'ultra'), ('Фокус', 'fokus'), ('Хронос', 'hronos'),
    ('Циклон', 'ciklon'), ('Частица', 'chastica'), ('Шарм', 'sharm'),
    ('Эпоха', 'epoha'), ('Юность', 'yunost'), ('Яркость', 'yarkost'),
    ('Альфа', 'alfa'), ('Бета', 'beta'), ('Омега', 'omega'),
    ('Пилот', 'pilot'), ('Куб', 'kub'), ('Сфера', 'sfera'),
    ('Конус', 'konus'), ('Призма', 'prizma'), ('Кристалл', 'kristall'),
    ('Аметист', 'ametist'), ('Топаз', 'topaz'), ('Сапфир', 'sapfir'),
    ('Рубин', 'rubin'), ('Изумруд', 'izumrud'), ('Гранит', 'granit'),
    ('Базальт', 'bazalt'), ('Кварц', 'kvarc'), ('Мрамор', 'mramor'),
    ('Янтарь', 'yantar'), ('Кобальт', 'kobalt'), ('Индиго', 'indigo'),
    ('Пурпур', 'purpur'), ('Багрянец', 'bagryanec'), ('Лазурь', 'lazur'),
    ('Бирюза', 'biryuza'), ('Малахит', 'malahit'), ('Оникс', 'oniks'),
    ('Агат', 'agat'), ('Хризолит', 'hrizolit'), ('Турмалин', 'turmalin'),
    ('Циркон', 'cirkon')]

JOBS = [
    'Архитектор', 'Дизайнер', 'Директор', 'Аналитик', 'Фотограф',
    'Менеджер проектов', 'Инженер', 'Редактор', 'Арт-директор',
    'Маркетолог', 'Продуктовый менеджер', 'Разработчик',
    'Копирайтер', 'Иллюстратор', 'UX/UI-дизайнер',
    'Графический дизайнер', 'Веб-дизайнер', 'Моушн-дизайнер',
    'Бренд-дизайнер', 'Промышленный дизайнер', 'Интерьерный дизайнер',
    'Ландшафтный дизайнер', 'Дизайнер одежды', 'Гейм-дизайнер',
    'UX-исследователь', 'Продакт-менеджер', 'Проджект-менеджер',
    'Программный менеджер', 'Скрам-мастер', 'Владелец продукта',
    'Бизнес-аналитик', 'Системный аналитик', 'Дата-аналитик',
    'BI-аналитик', 'Маркетинговый аналитик', 'Финансовый аналитик',
    'Инженер-программист', 'Frontend-разработчик', 'Backend-разработчик',
    'Fullstack-разработчик', 'Мобильный разработчик', 'DevOps-инженер',
    'QA-инженер', 'Тестировщик', 'Системный администратор',
    'Сетевой инженер', 'Инженер по безопасности', 'Data Scientist',
    'ML-инженер', 'AI-инженер', 'Инженер данных',
    'Архитектор ПО', 'Технический писатель', 'Тимлид',
    'Техлид', 'CTO', 'CEO', 'CFO', 'COO', 'CMO',
    'HR-менеджер', 'Рекрутер', 'HR-партнёр', 'Офис-менеджер',
    'Администратор проекта', 'Ассистент руководителя', 'Секретарь',
    'Бухгалтер', 'Экономист', 'Финансист', 'Аудитор',
    'Юрист', 'Адвокат', 'Нотариус', 'Логист',
    'Менеджер по закупкам', 'Менеджер по продажам', 'Аккаунт-менеджер',
    'Менеджер по маркетингу', 'SMM-менеджер', 'Контент-менеджер',
    'PR-менеджер', 'Бренд-менеджер', 'Event-менеджер', 'Продюсер',
    'Режиссёр', 'Сценарист', 'Оператор', 'Звукорежиссёр',
    'Видеомонтажёр', 'Аниматор', 'Художник', 'Скульптор',
    'Куратор', 'Галерист', 'Искусствовед', 'Переводчик',
    'Преподаватель', 'Методист', 'Наставник']

# Названия и должности из одной сферы деятельности.
SECTORS = [
    ('Студия', 'studio', ['Дизайнер', 'Арт-директор', 'Фотограф']),
    ('Бюро', 'buro', ['Архитектор', 'Инженер', 'Дизайнер интерьера']),
    ('Клиника', 'med', ['Стоматолог', 'Главный врач', 'Администратор']),
    ('Типография', 'print', ['Дизайнер', 'Технолог', 'Менеджер по печати']),
    ('Агентство', 'agency', ['Риелтор', 'Брокер', 'Менеджер по продажам']),
    ('Салон', 'salon', ['Стилист', 'Визажист', 'Парикмахер']),
    ('Центр', 'center', ['Психолог', 'Методист', 'Преподаватель']),
    ('Автосервис', 'auto', ['Механик', 'Мастер-приёмщик', 'Директор']),
]
CITIES = ['Москва', 'Самара', 'Казань', 'Екатеринбург', 'Пермь', 'Омск', 'Тюмень', 'Уфа']
STREETS = ['ул. Мира', 'ул. Садовая', 'ул. Ленина', 'ул. Лесная', 'пр. Победы']

def latin(text):
    letters = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
    codes = 'a b v g d e e zh z i y k l m n o p r s t u f kh ts ch sh sch - y - e yu ya'
    return text.lower().translate(str.maketrans(dict(zip(letters,codes.split())))).replace('-','')

def contact(r):
    # В нашем списке женские фамилии оканчиваются на «а».
    first, original = r.choice(NAMES)
    female = original.endswith('а')
    last = r.choice([s for _,s in NAMES if s.endswith('а') == female])
    middle = r.choice(['Сергеев','Павлов','Иванов','Андреев','Олегов','Романов','Игорев'])
    middle += 'на' if female else 'ич'
    name = r.choices([f'{first} {last}', f'{last} {first}', f'{last} {first} {middle}',
                      f'{last} {first[0]}. {middle[0]}.'], weights=[5,2,2,1])[0]

    brand, slug = r.choice(BRANDS)
    if r.random() < .5:
        sector, suffix, jobs = r.choice(SECTORS)
        company = f'{sector} «{brand}»'
        slug += '-' + suffix
        job = r.choice(jobs)
    else:
        company = r.choice([brand, brand.upper(), f'ООО «{brand}»', f'{brand} Групп'])
        job = r.choice(JOBS)

    n = r.randint(1000000, 9999999)
    phone = f'+7 (000) {n//10000} {n//100%100:02} {n%100:02}'
    domain = slug + r.choice(['.ru','.ru','.com','.pro','.org'])
    user = r.choice([latin(last), latin(first)[0]+'.'+latin(last), 'info', 'office', 'hello', 'sales'])
    data = dict(company=company, name=name, position=job, phone=phone, email=user+'@'+domain)
    if r.random() < .24:
        data['address'] = f'{r.choice(CITIES)}, {r.choice(STREETS)}, {r.randint(1,99)}'
    return data

def decorate(d, k, accent, ink, bg, r):
    # Рисуем только в свободных зонах шаблона.
    def rings(x,y,radius):
        for size in range(radius, 5, -r.randint(16,33)):
            d.ellipse((x-size,y-size,x+size,y+size),outline=accent,width=5)
    def dots(x,y,n,m):
        a = r.randint(5,13)
        for i in range(n):
            for j in range(m):
                d.circle((x+i*39,y+j*39),a,fill=accent)
    def flower(x,y,s):
        for i in range(12):
            u=i*pi/6
            d.circle((x+s*cos(u),y+s*sin(u)),s*.43,fill=accent)
    if k==1:
        flower(1070,137,68)
        d.line((65,462,1190,462),ink,3)
    elif k==2:
        d.rectangle((0,0,466,756),accent)
        d.rectangle((33,33,433,723),bg)
        dots(136,140,5,2)
    elif k==3:
        d.line((340,210,920,210),accent,6)
        d.circle((630,210),20,accent)
        d.line((340,461,920,461),accent,6)
    elif k==4:
        rings(0,0,492)
        d.rectangle((0,0,26,756),accent)
    elif k==5:
        d.rectangle((0,193,1260,228),accent)
        d.line((650,325,650,598),ink,3)
        dots(1070,692,5,1)
    elif k==6:
        d.polygon([(780,0),(1260,0),(1260,435)],accent)
        rings(1190,82,293)
    elif k==7:
        d.rectangle((0,530,1260,541),accent)
        d.rectangle((0,724,1260,756),accent)
        flower(155,377,63)
        flower(1105,377,63)
    elif k==8:
        d.line((600,0,600,756),accent,14)
        dots(80,251,8,3)
    elif k==9:
        for i in [31,49]:
            d.rectangle((i,i,1260-i,756-i),outline=accent,width=5)
    elif k==10:
        for i in range(6):
            d.line((0,324+i*19,1260,260+i*19),accent,6)
    elif k==11:
        d.ellipse((-380,-20,505,790),accent)
        d.circle((200,380),151,bg)
        flower(200,380,79)
    elif k==12:
        d.polygon([(693,0),(1260,0),(1260,413)],accent)
        d.polygon([(0,504),(0,756),(497,756)],accent)
    elif k==13:
        rings(297,379,292)
        d.rectangle((33,284,565,478),bg)
    elif k==14:
        dots(50,51,9,4)
        dots(892,576,9,4)
    elif k==15:
        d.rectangle((683,0,697,756),accent)
        rings(262,0,356)
    elif k==16:
        d.rectangle((0,562,1260,572),ink)
        for x in range(790,1210,63):
            d.rectangle((x,0,x+40,r.randint(175,500)),accent)
    elif k==17:
        for y in range(-100,850,113):
            d.polygon([(0,y),(265,y+94),(265,y+180),(0,y+86)],accent)
    elif k==18:
        d.rectangle((0,245,1260,264),accent)
        flower(155,497,78)
        dots(1034,410,5,5)
    elif k==19:
        rings(1260,0,685)
        d.rectangle((0,247,1260,756),bg)
    elif k==20:
        d.rounded_rectangle((24,26,560,730),radius=240,outline=accent,width=22)
        d.line((668,342,1260,342),accent,8)
    elif k==21:
        rings(0,376,235)
        rings(1260,376,235)
    elif k==22:
        d.polygon([(524,756),(615,0),(660,0),(569,756)],accent)
        dots(76,385,8,3)
    elif k==23:
        for j in range(3):
            d.circle((772+j*147,386),64,fill=accent if j!=1 else ink)
        d.line((70,260,1190,260),accent,4)
    elif k==24:
        d.rectangle((0,0,265,756),accent)
        for y in range(70,740,77):
            d.circle((132,y),r.randint(14,32),bg)

@lru_cache(maxsize=256)
def font(face,size):
    return ImageFont.truetype(face+'.ttf',size)

def make_card(k,r):
    data = contact(r)
    bg,ink,accent = ['#'+v for v in r.choice(PALETTES)]
    img = Image.new('RGB',(1260,756),bg)
    d = ImageDraw.Draw(img)
    decorate(d,k,accent,ink,bg,r)
    regular,bold = r.choice(FONTS)
    brand = r.choice(FONTS)[1]
    fields = {}
    contacts = [key for key in ('phone','email','address') if key in data]
    r.shuffle(contacts)
    groups = [['company'],['name','position'],contacts]
    for block, keys in zip(LAYOUTS[k-1],groups):
        x,y,w,align = block
        if keys is contacts and k in (1,2,5,6,8,11,12,14,15,16,17,20,22,23,24):
            align = r.choice(['l','c','r'])
        x += r.randint(-9,9)
        y += r.randint(-11,11)
        gap = r.randint(62,70) if keys is contacts else 78
        for j,key in enumerate(keys):
            text = data[key]
            face,size = regular,r.randint(38,46)
            if key=='company':
                face,size = brand,r.randint(64,85)
            if key=='name':
                face,size = bold,r.randint(66,86)
            if key=='position':
                size = r.randint(35,42)
            # Ускоряем подбор кегля для длинных строк.
            size = min(size, int(size*w/font(face,size).getlength(text)))
            while font(face,size).getlength(text)>w:
                size -= 2
            f = font(face,size)
            # Центрируем по видимой части букв и записываем их границы.
            a,b,c,e = f.getbbox(text)
            left = x + int((w-c+a)*{'l':0,'c':.5,'r':1}[align])
            top = int(y+(j-(len(keys)-1)/2)*gap-(e-b)/2)
            pos = (left-a,top-b)
            d.text(pos,text,font=f,fill=ink)
            fields[key] = dict(text=text,bbox=d.textbbox(pos,text,font=f))
    return img,dict(template=k,fields=fields)

def generate(count,seed,out):
    if out.exists() and any(out.glob('card_*')):
        raise FileExistsError('Здесь уже есть карточки. Укажи новую папку через --out.')
    out.mkdir(parents=True,exist_ok=True)
    r = random.Random(seed)
    for i in range(count):
        img,labels = make_card(i%len(LAYOUTS)+1,r)
        path = out / f'card_{i+1:04}'
        img.save(path.with_suffix('.png'))
        path.with_suffix('.json').write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=24)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--out',type=Path,default=Path('cards'))
    args = parser.parse_args()
    generate(args.count,args.seed,args.out)


