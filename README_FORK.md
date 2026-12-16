# spektrafilm 性能分支说明

这是 [andreavolpato/spektrafilm](https://github.com/andreavolpato/spektrafilm) 的一个分支（`perf-fused-kernels-cuda`）。模拟算法和胶片数据与上游相同，这里只说明本分支多出来的东西。项目本身的介绍、安装和 GUI 用法见 [README.md](README.md)。

本分支增加了三样东西：

- **GPU 加速**：整条模拟管线可以在 NVIDIA 显卡上运行。
- **命令行批处理**：给图片路径，直接输出胶片模拟结果，不用打开界面。
- **自动识别色彩空间**：导入图片时从文件里读出色彩空间，不用手动选。

## 安装

先按 [README.md](README.md#installation) 装好项目，需要 Python 3.13。

要用 GPU，再装两个包。它们没有写进 `pyproject.toml`，需要手动安装：

```bash
pip install cupy-cuda12x numba-cuda
```

- 需要 NVIDIA 显卡和支持 CUDA 12 的驱动。
- 不装这两个包也能用，程序会在 CPU 上运行。

## 命令行批处理

```bash
python -m spektrafilm_gui.batch 照片.jpg
```

结果保存在原图旁边，文件名加 `_spektrafilm` 后缀，例如 `照片_spektrafilm.jpg`。

如果重新安装过项目（`pip install -e .`），也可以用短命令 `spektrafilm-run` 代替 `python -m spektrafilm_gui.batch`。

### 常用写法

```bash
# 多张图片或整个文件夹，输出到指定目录
python -m spektrafilm_gui.batch a.tif b.nef 某个文件夹 -o 输出目录

# 只有一张图时，-o 可以直接写输出文件名
python -m spektrafilm_gui.batch 照片.jpg -o 结果.tif

# 换胶片和相纸，输出 16 位 TIFF
python -m spektrafilm_gui.batch 照片.jpg --film kodak_portra_400 --paper kodak_portra_endura --format tif

# 列出所有可选的胶片和相纸
python -m spektrafilm_gui.batch --list-stocks
```

### 参数

| 参数 | 作用 | 默认值 |
|---|---|---|
| `inputs` | 图片文件、RAW 文件或文件夹，可以写多个 | 必填 |
| `-o`, `--output` | 输出文件（仅一张图时）或输出文件夹 | 保存在原图旁边 |
| `--format` | 输出格式：`jpg`、`png`、`tif`、`exr` | `jpg` |
| `--film` | 胶片型号 | `kodak_gold_200` |
| `--paper` | 相纸型号 | `kodak_supra_endura` |
| `--device` | `auto`、`cpu` 或 `cuda` | `auto` |
| `--list-stocks` | 列出胶片和相纸后退出 | |

### 处理方式

每张图走的流程等同于在 GUI 里不改任何参数，加载后点 Scan：

- **参数**：使用 GUI 的出厂默认值，完整分辨率，包含颗粒、光晕等全部效果。
- **普通图片**（JPEG、PNG、TIFF、EXR）：色彩空间从文件里读，规则见下文。
- **RAW 文件**：按机内白平衡解成线性 ProPhoto RGB 后再模拟。
- **输出**：sRGB，并嵌入对应的 ICC；原图的 EXIF 等元数据会复制过去。
- **文件夹**：只处理该文件夹下的图片，不进入子文件夹，并跳过文件名以 `_spektrafilm` 结尾的文件。
- **出错**：某张图失败不会中断整批，结束时会报告失败数量，退出码为 1。

每次启动都要加载和编译计算内核，第一张图会慢很多。一次给多张图比一张一张运行划算。

## GPU 加速

批处理命令在检测到可用显卡时会自动使用 GPU。GUI 需要用环境变量打开：

```powershell
$env:SPEKTRAFILM_DEVICE = 'cuda'
$env:SPEKTRAFILM_DTYPE = 'float32'
$env:CUPY_GPU_MEMORY_LIMIT = '1600000000'
spektrafilm
```

| 环境变量 | 作用 |
|---|---|
| `SPEKTRAFILM_DEVICE` | 设为 `cuda` 用 GPU 计算；不设则用 CPU |
| `SPEKTRAFILM_DTYPE` | 设为 `float32` 用单精度，更快，显存减半 |
| `CUPY_GPU_MEMORY_LIMIT` | 显存上限，单位是字节；显存小的显卡建议设置 |

### 速度和显存

以下数据在 RTX 2000 Ada（8 GB）笔记本上测得，使用 CUDA 和 float32：

| 图片大小 | 完整扫描耗时 | 整个进程占用显存 | 可用的最小显存上限 |
|---|---|---|---|
| 16 MP | 约 0.44 秒 | 约 1.1 GB | 1000 MiB |
| 24 MP | 没测 | 约 1.6 GB | 1500 MiB |

- 耗时不含读取和保存文件，也不含首次运行的内核编译。
- 在 GUI 里只改相纸或扫描参数时，会复用已显影的胶片结果，16 MP 约 0.12 秒。
- 显存上限设得比表中更低会报显存不足。
- 目标之一是能在 4 GB 的老显卡（如 Quadro M2200）上运行，但还没有在这类显卡上实测过。

### 与 CPU 结果的差别

GPU 和 CPU 的输出不完全相同：

- 颗粒是随机生成的，两条路径的随机数不同，逐像素本来就不会一致。
- 除颗粒外还存在少量数值差异，原因尚未查明。

GUI 中复用胶片结果时，颗粒图案会保持不变，直到修改胶片侧的参数或更换图片。

## 自动识别色彩空间

导入普通图片时（GUI 和批处理都一样），程序按下面的顺序判断色彩空间和是否需要解码传递曲线：

1. **内嵌的 ICC 配置文件**：读出三原色和传递曲线，和支持的色彩空间比对。
2. **EXR 的 `chromaticities` 属性**：按线性数据处理。
3. **EXIF 标签**：能识别 sRGB，以及相机直出的 Adobe RGB。
4. **以上都没有**：当作 sRGB。

支持识别的色彩空间：sRGB、Display P3、DCI-P3、Adobe RGB (1998)、ITU-R BT.2020、ProPhoto RGB、ACES2065-1。

需要注意：

- **GUI 每次导入都会重设**"Input color space"和"Apply CCTF decoding"两个选项，导入后仍可手动修改。状态栏会显示判断依据。
- **没有任何标签的文件**：8 位和 16 位整数文件当作编码过的 sRGB；浮点文件（EXR、32 位 TIFF）当作线性 sRGB。
- **ICC 不属于上述七种空间时**（例如显示器配置文件、ACEScg）也当作 sRGB，状态栏会指出是哪个配置文件没有识别出来。
- **RAW 文件不走这套逻辑**。RAW 本身没有色彩空间，由解 RAW 的步骤直接转到工作空间。
- 识别逻辑用项目自带的 ICC 文件和程序自己导出的图片验证过；Lightroom、Photoshop、手机等来源的真实文件还没有系统测试。

## 测试

```bash
python -m pytest tests -q
```

GPU 相关的测试在没有可用显卡时会自动跳过。

目前有 5 个测试失败，它们与本分支的改动无关：

- `tests/test_regression_baselines.py` 中的 3 个快照测试
- `tests/gui/test_layout.py::test_build_controls_panel_places_gamut_compression_sections_on_advanced_tab`
- `tests/test_lut_mode.py::test_lut_mode_digest_disables_every_dangerous_effect`

## 代码位置

| 内容 | 文件 |
|---|---|
| 命令行批处理 | [src/spektrafilm_gui/batch.py](src/spektrafilm_gui/batch.py) |
| 色彩空间识别 | [src/spektrafilm/utils/color_space_detect.py](src/spektrafilm/utils/color_space_detect.py) |
| GPU 计算内核 | [src/spektrafilm/gpu/kernels.py](src/spektrafilm/gpu/kernels.py) |
| 胶片结果复用 | [src/spektrafilm/runtime/pipeline.py](src/spektrafilm/runtime/pipeline.py) |

## 许可

与上游相同，见 [README.md](README.md) 和 [SPEKTRAFILM_LICENSE.txt](SPEKTRAFILM_LICENSE.txt)。
