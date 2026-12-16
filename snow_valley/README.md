# 隔窗 · 雪谷飞鸟

用 Blender（Python API）程序化建模、Cycles 渲染的一张静帧：从山间小屋的木窗里，拍下一群鸦科鸟飞过雪谷的瞬间。

![render](renders/snow_valley_birds.jpg)

## 场景构成

| 部分 | 做法 |
| --- | --- |
| 雪谷地形 | `terrain.py`：numpy 版 Perlin / 脊状多重分形噪声 + 域扭曲，叠出 U 形冰川谷、两侧山脉、谷底尽头的主峰，以及小屋所在的陡降台地。网格按"相机极坐标"铺设（方位角 × 对数距离），近处密、远处疏，屏幕上的三角形密度大致均匀（最终版约 445 万顶点）；每个顶点按自身网格间距滤掉过细的噪声倍频，远山不会出现锯齿状的走样。 |
| 雪 / 岩石 | 着色器按坡度（法线 Z）+ 噪声决定积雪，陡坡露岩、缓坡积雪。关键是一组"顺坡噪声"：沿局部下坡方向拉长、横向很窄（4 个固定朝向按坡向加权混合，避免逐点旋转坐标把噪声搅乱），于是岩石呈顺着落水线的岩肋和雪沟，而不是各向同性的迷彩斑块。同一组噪声做成低频凹凸，补足远处网格分辨不出的起伏（刻意带限，防止凹凸在 12 km 外走样成噪点）。岩石本身有层理纹和岩缝积雪。 |
| 河流 | 谷底蜿蜒的河，在着色器里按与地形相同的解析曲线逐像素计算：大部分封冻覆雪，间断露出暗色水面。 |
| 云杉林 | `trees.py`：每棵云杉由一层层下垂的星形枝层堆成，上表面积雪、枝梢和背面露出深绿针叶；5 个变体，用几何节点按坡度、海拔、林窗噪声实例化约 34 万棵，一直铺到 12 km 外。 |
| 鸟群 | `birds.py`：鸦科体型（流线身体、扇形尾、末端分叉的初级飞羽），7 种振翅姿态（滑翔 / 上挥 / 下拍 / 收翅等）。约 70 只沿一条弯曲路径分成几个疏密不同的小群，斜向飞入山谷深处，近大远小；另有两只贴着窗外掠过。 |
| 窗与屋内 | `window.py`：左窄右宽的木窗（竖棂偏左、上方横棂），木纹为程序化年轮纹；玻璃是薄片（透明 + 菲涅尔反射）。玻璃内侧的霜花是程序化的"蕨叶状冰晶"——每个 Voronoi 晶胞里一根主干加两侧斜出的羽枝，三个尺度叠加，从窗格底边和角落向内生长；窗外下框和横棂上有积雪。屋内两盏隐藏的暖色面光。 |
| 光与大气 | Cycles 物理天空（多重散射模型），太阳仰角 17°、从左前方斜照：右侧山坡和远处主峰受光，左侧山体和谷底在阴影里。山谷里充满一层均匀散射介质，形成空气透视。 |
| 相机 | 35 mm、f/11，对焦约 45 m（鸟群），窗框和霜花略虚。AgX 色彩管理。 |

## 复现

需要 Python 3.13 和 PyPI 上的 `bpy`（Blender 5.3 的 Python 模块版，自带 Cycles）：

```bash
python3.13 -m venv .venv && .venv/bin/pip install bpy==5.3.1
cd snow_valley
# 快速预览（几分钟）
../.venv/bin/python build.py --quality preview --res 1200 --out renders/preview.png
# 最终渲染：输出线性 EXR，再冲洗成 PNG/JPG
../.venv/bin/python build.py --quality final --res 2400 --out renders/final.exr
../.venv/bin/python develop.py renders/final.exr renders/snow_valley_birds   # 默认 曝光 -3.15、AgX Medium High Contrast
```

常用参数：`--quality draft|preview|final`（网格密度、树密度、采样数）、`--res` 宽度像素、`--samples`、`--border x0,x1,y0,y1` 只渲染局部、`--only terrain,trees,window,birds,haze` 只构建部分场景、`--save-blend path.blend` 保存工程。

构图、太阳、鸟群位置等都在 `build.py` 顶部的常量里（`SUN_ELEVATION`、`SUN_ROTATION`、`CAM_*`、`FLOCK*`）。
