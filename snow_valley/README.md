# 隔窗 · 雪谷飞鸟

用 Blender（Python API）程序化建模、Cycles 渲染的一张静帧和一段 10 秒短视频：从山间小屋的木窗里，拍下一群鸦科鸟飞过雪谷的瞬间。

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

## 短视频

[`renders/snow_valley_birds.mp4`](renders/snow_valley_birds.mp4)：10 秒、24 fps、1920×1280。鸟群从小屋左侧上方斜插进画面，掠过窗前，在右边窗格里向左转弯，飞回山谷深处。第 4 秒那一帧就是上面的静帧：每只鸟都在静帧里的位置，姿态也一样。

`animate.py` 负责动画。相机不动，所以只有鸟需要逐帧渲染：

1. **底片**：不含鸟的完整场景，用最终画质渲染一次。
2. **玻璃遮罩**：每个像素的玻璃有多少是透明的（被霜花挡住的部分看不见窗外的鸟）。用同样的镜头和景深渲染一次。
3. **鸟**：逐帧只渲染鸟，透明背景，带真实运动模糊（180° 快门）。
   - 窗框、墙和地形是 holdout：它们挡住从后面飞过的鸟，但仍参与光照，雪地照样从下方把鸟照亮。
   - 地形的 holdout 用一个混合着色器实现：相机射线看到 holdout，其他射线看到真实材质。Cycles 会跳过混合中用不到的一侧，所以比物体级 holdout 快一倍多，输出逐位相同。
   - 只渲染玻璃所在的矩形区域。4 核 CPU 每帧约 16 s。
4. **合成**：`底片 × (1 − α·T) + 鸟 × T`（T = 遮罩 × 玻璃透过率），按静帧同样的 AgX 曝光冲洗，再用 ffmpeg 编码成 H.264。

鸟的运动：

- **路线**：中段就是静帧里的贝塞尔曲线。之前接一段从屋檐左侧俯冲下来的入场，之后接一个左转弯，转回山谷。转弯按协调转弯倾斜，tan φ = v²κ/g。每只鸟保持它在静帧里相对路线的偏移，速度约 11 m/s。
- **振翅**：用周期 Catmull-Rom 插值穿过 8 个关键姿态，频率 2.9–3.6 Hz。一个慢变的随机信号控制间歇滑翔。
- **起伏与蛇行**：每只鸟有上下起伏和左右蛇行，倾斜角与侧移相匹配。离得很近的鸟同步起伏，不会互相穿过。
- **运动模糊**：Cycles 计算子帧时同样会调用 Python 的 `frame_change_pre` 帧处理器。每只鸟有独立网格和一个强度为 0 的变形修改器，这样 Cycles 会记录翅膀的形变，而不只是整体位移。

```bash
cd snow_valley
../.venv/bin/python build.py --quality final --res 1920 --samples 128 --only terrain,trees,window,haze --out anim/plate.exr
../.venv/bin/python animate.py mask  --res 1920 --samples 256 --out anim/mask.exr
../.venv/bin/python animate.py birds --res 1920 --out anim/birds        # 240 帧
../.venv/bin/python animate.py comp  --plate anim/plate.exr --mask anim/mask.exr --birds anim/birds \
    --out anim/frames --video renders/snow_valley_birds.mp4
```

简化之处：

- 霜花后面的鸟只是按比例变淡，没有被霜花散射成一团模糊的影子。
- 鸟在雪地上的影子没有渲染（离地几十米以上，在画面里本来也看不出）。
