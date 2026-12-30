"""Draw the README workflow with Pillow, using the same palette as the EDA."""
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
S = 3
im = Image.new('RGB', (1040*S, 382*S), '#F4F7FA')
draw = ImageDraw.Draw(im)
blue, red, dark, muted = '#375777', '#9e432d', '#172e44', '#41586C'
fonts = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'


def label(x, y, title, size=16, color=dark, bold=False):
    file = 'msyhbd.ttc' if bold else 'msyh.ttc'
    font = ImageFont.truetype(str(fonts/file), round(size*S))
    draw.text((x*S, y*S), title, font=font, fill=color, anchor='lm')


def panel(x, y, w, h, color):
    draw.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius=10*S,fill=color)


def arrow(points, color):
    draw.line([(x*S,y*S) for x,y in points],fill=color,width=2*S)
    x,y=points[-1]
    draw.polygon([(x*S,y*S),((x-9)*S,(y-5)*S),((x-9)*S,(y+5)*S)],fill=color)


label(28,30,'每 15 分钟更新一次观测',20,dark,True)
label(350,30,'两种预警方法',20,dark,True)
label(778,30,'同一目标窗口',20,dark,True)
panel(25,62,265,235,dark)
label(46,92,'历史信息',21,'white',True)
for j,t in enumerate(['近期功率与波动','过去七天同一时刻的功率','辐照度等现场气象观测','电站与日历信息']):
    label(46,135+j*33,t,16,'#e5eef6')
panel(350,62,363,106,'#dce8f3')
panel(350,191,363,106,'#f6e6de')
for y,c,title,t1,t2 in [
    (62,blue,'A   从功率曲线识别骤降','极端随机树回归预测未来 16 步','比较最新一轮与三轮预报的降幅'),
    (191,red,'B   直接估计骤降概率','极端随机树分类使用相同的 102 个特征','预测窗口内至少发生一次骤降的概率')]:
    arrow([(290,180),(316,180),(316,y+53),(343,y+53)],c)
    arrow([(713,y+53),(771,y+53)],c)
    label(370,y+25,title,18,c,True)
    label(370,y+56,t1,15)
    label(370,y+82,t2,15)
panel(778,62,237,235,'white')
label(797,92,'提前 30 分钟',20,dark,True)
label(797,126,'预警随后 1 小时',17,blue,True)
label(797,172,'以 15 分钟降幅达到',16,muted)
label(797,198,'装机容量的 10% 为准',16,muted)
label(797,251,'窗口评分与事件命中',17,dark,True)
for x,t,v in [(27,'2019 年','训练模型'),(278,'2020 年 1–2 月','选择参数'),(529,'2020 年 3 月','校准阈值'),(780,'2020 年 4–12 月','回测评价')]:
    label(x,328,t,15,muted)
    label(x,355,v,17,dark,True)
im.resize((2080,764),Image.Resampling.LANCZOS).save(ROOT/'docs/workflow.png')
