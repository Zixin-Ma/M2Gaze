# M2Gaze 数据使用指南

[中文数据集主页](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) · [English guide](data-usage.md) · [项目主页](https://zixin-ma.github.io/M2Gaze/) · [代码](https://github.com/Zixin-Ma/M2Gaze)

[申请访问](#申请访问) · [交互预览](#交互预览) · [试读样例](#试读样例) · [完整下载](#完整下载) · [标注格式](#标注格式) · [预览表](#预览表) · [评测协议](#评测协议)

## 申请访问

登录魔搭，在 [M2Gaze 数据集主页](https://www.modelscope.cn/datasets/McCarthy/M2Gaze) 上方提交下载申请。可用中文或英文填写。审核通过后，请使用同一账号下载。

1. **申请人信息**　填写姓名、机构邮箱、学校或单位全称、学院或部门、当前身份及研究方向。负责人一栏填写导师或项目负责人。若由本人负责，填“本人”即可。
2. **项目计划**　用两三句话说明研究问题、计划使用的视角或标注，以及预期成果。身份和主要用途可填下表中的名称或编号。选“其他”时请补充说明。
3. **许可与隐私**　阅读许可后再确认。申请信息仅用于审核与相关联系。请勿在表单中填写访问令牌、证件号码或未公开的项目细节。

| 字段 | 可选项（填一项） |
| --- | --- |
| 5 身份 | R1 本科生 · R2 硕士生 · R3 博士生 · R4 博士后 · R5 高校教师 · R6 科研人员 · R7 工程师 · R8 其他 |
| 8 用途 | U1 方法研究 · U2 论文复现 · U3 基准评测 · U4 学位论文 · U5 课程教学 · U6 其他非商业用途 |

> **填写示例 · R2 硕士生 / U4 学位论文**　我计划研究增加道路视角能否降低驾驶员注视目标的三维定位误差。我将使用十路 RGB 图像、相机标定和目标坐标，按身份进行三折评测，并在硕士论文中报告各折的误差。

### 命令行登录

如需使用命令行下载，请安装魔搭客户端，并根据提示输入获批账号的访问令牌。除特别说明外，以下各节都从同一个工作目录开始执行。

```bash
python -m pip install -U modelscope
modelscope login
```

## 交互预览

[下载离线浏览器](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze.html?view=false)，双击 `M2Gaze.html` 即可查看 36 个注视事件。也可通过命令行下载。

```bash
modelscope download McCarthy/M2Gaze examples/M2Gaze.html --repo-type dataset --local-dir M2Gaze_demo
```

用浏览器打开 `M2Gaze_demo/examples/M2Gaze.html`。文件可离线使用，支持中英文切换、按座位和目标筛选、左右方向键翻页及标注开关。青色框标出乘员，橙色实线环标出有效目标。虚线环仅表示被遮挡目标的几何投影。

## 试读样例

样例来自 `group_01/run_01` 的第 1 帧，包含十张原始 PNG、四名乘员、相机标定、该帧的四张标注表和读取脚本。解压和读取只需 Python 3.10 及以上版本的标准库。

若已通过网页[下载试读包](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/resolve/master/examples/M2Gaze_sample.zip?view=false)，将 ZIP 放入 `M2Gaze_demo/examples/`，跳过第一条下载命令即可。

```bash
modelscope download McCarthy/M2Gaze examples/M2Gaze_sample.zip --repo-type dataset --local-dir M2Gaze_demo
python -m zipfile -e M2Gaze_demo/examples/M2Gaze_sample.zip M2Gaze_sample
cd M2Gaze_sample
python tools/dataset_reader.py group_01/run_01 --camera V1 --seat Driver --limit 1
```

在 `M2Gaze_sample` 目录中运行下面的示例，用乘员视角 `V1` 与前向视角 `F` 读取同一事件。预期输出为目标类别和原图上的像素坐标。

```python
from pathlib import Path
from tools.dataset_reader import iter_samples

run = Path("group_01/run_01")
views = {
    s["camera_id"]: s
    for s in iter_samples(run, seats={"Driver"}, cameras={"V1", "F"})
    if s["frame_id"] == 1
}
face, road = views["V1"], views["F"]
assert face["sample_key"][:3] == road["sample_key"][:3]
print(road["target_type"])
if road["projection"]["valid"]:
    u, v = road["projection"]["target_supervision_uv_px"]
    print(round(u, 2), round(v, 2))
```

```text
Vehicle
704.11 556.21
```

## 完整下载

使用 [M2GTE](https://github.com/Zixin-Ma/M2Gaze) 默认路径时，在代码仓库的上一级目录执行本节命令，使 `M2Gaze_data/` 与代码仓库并列。

每个 ZIP64 包包含一个独立身份分组、对应图像和标注，以及相同的公共工具和文档。保留全部压缩包和解压文件建议预留 **404 GiB**。如仍在试读目录，请先返回工作目录。

| 文件 | 大小 | 身份 | 采集次数 | 图像 |
| --- | ---: | ---: | ---: | ---: |
| `M2Gaze_group_01.zip` | 66.39 GiB | 8 | 20 | 20,000 |
| `M2Gaze_group_02.zip` | 67.22 GiB | 8 | 20 | 20,000 |
| `M2Gaze_group_03.zip` | 67.71 GiB | 8 | 20 | 20,000 |
| **合计** | **201.31 GiB** | **24** | **60** | **60,000** |

```bash
modelscope download McCarthy/M2Gaze --repo-type dataset --local-dir M2Gaze_download --include "M2Gaze_group_*.zip" ARCHIVE_SHA256SUMS
```

只需第一组时，将通配符改为 `M2Gaze_group_01.zip`，仅比对校验表中的对应行，并只执行第一条解压命令。单组读取时将具体采集目录（例如 `M2Gaze_data/group_01/run_01`）传给读取器。

**校验压缩包**　完整下载后，在 Linux 上执行自动校验，或在 PowerShell 中将输出与清单逐项比对。

```bash
# Linux
(cd M2Gaze_download && sha256sum -c ARCHIVE_SHA256SUMS)
```

```powershell
# Windows PowerShell
Get-FileHash M2Gaze_download/M2Gaze_group_*.zip -Algorithm SHA256 | Format-List
Get-Content M2Gaze_download/ARCHIVE_SHA256SUMS
```

**解压与检查**　三组解压到同一个 `M2Gaze_data` 目录。完整性检查默认校验解压后的元数据，追加 `--all` 可校验全部 PNG。请使用压缩包内随附的 `SHA256SUMS`。

```bash
python -m zipfile -e M2Gaze_download/M2Gaze_group_01.zip M2Gaze_data
python -m zipfile -e M2Gaze_download/M2Gaze_group_02.zip M2Gaze_data
python -m zipfile -e M2Gaze_download/M2Gaze_group_03.zip M2Gaze_data
python M2Gaze_data/tools/verify_release.py M2Gaze_data
```

## 标注格式

每组 20 次采集，每次 100 个同步时刻。每个时刻有 4 路座舱图像（`V1–V4`）和 6 路车外图像（`F`、`FL`、`FR`、`B`、`BL`、`BR`），分辨率均为 1920 × 1080。19,800 个事件对应 198,000 条投影记录。

```text
M2Gaze_data/
├── dataset_manifest.json
├── statistics_summary.json
├── DATASET_SCHEMA_4_1.md
├── SHA256SUMS
├── group_01/
│   └── run_01/
│       ├── manifest.json
│       ├── frames.jsonl
│       ├── gaze_samples.jsonl
│       ├── targets.jsonl
│       ├── projections.jsonl
│       └── images/{camera_id}/{frame_id:06d}.png
├── group_02/
├── group_03/
├── tools/
└── examples/extract_gaze.py
```

| 文件 | 含义 | 关联键（同一 `run_id` 内） |
| --- | --- | --- |
| `manifest.json` | 乘员、座位、环境和相机内外参 | `run_id` |
| `frames.jsonl` | 时间戳、车辆位姿及运动 | `frame_id` |
| `gaze_samples.jsonl` | 身份、头姿、双眼起点与方向、目标编号 | `frame_id, seat_id` |
| `targets.jsonl` | 目标类别与三维世界坐标 | `frame_id, target_id` |
| `projections.jsonl` | 人脸框、五点关键点、目标投影与可见性 | `frame_id, seat_id, camera_id` |

- **坐标系**　`position_world_m` 是以米计的世界坐标。车辆坐标轴依次向前、向右、向上，相机坐标轴依次向右、向下、向前。变换方向向量时只使用旋转部分。四元数顺序为 `xyzw`。
- **二维监督**　`in_frame` 表示投影在图像范围内，`visible` 表示无遮挡，`valid` 表示可监督。仅在 `valid` 为真时使用 `target_supervision_uv_px`。被遮挡的目标仍可能有 `target_projected_uv_px`。
- **眼部可见性**　`--eyes-visible-only` 只检查当前视角的双眼关键点。通过 `anatomical_side` 将按图像左右排列的二维关键点与三维解剖侧对应。
- **目标类别**　按 `target_id` 关联同一帧的目标，从 `type` 读取类别。多名乘员可以注视同一目标。

| 场景 | 类别 |
| --- | --- |
| 座舱与乘员 | `CenterConsole`, `InstrumentCluster`, `InteriorRearviewMirror`, `SideMirror`, `OccupantFace` |
| 道路与环境 | `CrosswalkConflictZone`, `Landscape`, `Lane`, `Pedestrian`, `TrafficLight`, `Vehicle` |

获批后可查阅 [字段定义](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/DATASET_SCHEMA_4_1.md?status=1) · [数据清单](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/dataset_manifest.json?status=1) · [统计报告](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/statistics_summary.json?status=1)

### 预览表

[数据预览](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/dataPeview) 中的 `preview` 分片共包含 36 个事件。每行是一名乘员的一个事件，含两个同步视角、相机编号、目标类别、可见性、世界坐标和来源帧。可直接下载对应 Parquet 分片。

```bash
modelscope download McCarthy/M2Gaze --repo-type dataset --local-dir M2Gaze_demo --include "data/preview-*.parquet"
python -m pip install pyarrow
```

```python
import pyarrow.parquet as pq

data = pq.read_table("M2Gaze_demo/data")
print(data.num_rows, data["valid"].to_pylist().count(True))
# 36 34
```

这 36 条样例覆盖 11 类目标，四个座位各 9 条，三个分组各 12 条。34 条有有效的目标像素，2 条展示遮挡情况。预览图为 768 × 432，`target_u_px` 和 `target_v_px` 基于 1920 × 1080 原图，绘制到预览图时两轴均乘以 0.4。样例用于检查格式，不参与独立评测。

## 评测协议

**论文采用三折跨身份评测。** 三组身份互不重叠，每折使用两组的 16 个身份训练，并在另一组的 8 个身份上测试。依次留出每组一次。同一次采集的所有帧、视角与衍生样本必须保留在同一划分中。

`dataset_manifest.json` 中的 `suggested_split` 另提供固定的训练、验证、测试划分，依次对应 `group_01`、`group_02`、`group_03`。复现论文时请采用三折评测。参考 [环境安装](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/installation.md) 和 [M2GTE 复现指南](https://github.com/Zixin-Ma/M2Gaze/blob/main/guides/reproduction.md)。

### 采集范围与局限

数据使用 Unreal Engine 5.8、City Sample 和 MetaHuman 合成。60 次采集中，四人、三人、两人场景分别有 30、18、12 次。光照、天气和乘员组合随采集变化。采样间隔并不固定，时序分析请读取 `timestamp_s`。在未见身份上的表现反映同一仿真场景分布内的泛化能力，真实道路表现需要另行验证。

下表为车辆坐标系下的实测目标方向范围，偏航角向右为正，俯仰角向上为正。

| 座位 | 事件数 | 偏航角（°） | 俯仰角（°） |
| --- | ---: | ---: | ---: |
| `Driver` | 6,000 | −46.26 … 75.36 | −24.71 … 14.74 |
| `FrontPassenger` | 4,600 | −43.91 … 42.55 | −21.86 … 8.97 |
| `RearPassengerLeft` | 4,600 | −103.21 … 41.71 | −9.57 … 5.32 |
| `RearPassengerRight` | 4,600 | −90.79 … 78.20 | −8.55 … 5.54 |

完整解压后，可用以下命令提取驾驶员标签并重算数据集统计。

```bash
python M2Gaze_data/examples/extract_gaze.py M2Gaze_data --camera V1 --seat Driver --eyes-visible-only --limit 10
python M2Gaze_data/tools/reproduce_dataset_statistics.py M2Gaze_data --output recomputed_statistics.json
```

## 引用与许可

**论文** · [arXiv:2612.20092](https://arxiv.org/abs/2612.20092) · [PDF](https://arxiv.org/pdf/2612.20092) · [BibTeX](../README.md#citation)

**数据集**

> Zixin Ma (2026). *M2Gaze Dataset*. Release `public_release_cleanup_v1_20261005`. [ModelScope](https://www.modelscope.cn/datasets/McCarthy/M2Gaze).

原创标注、文档、数据库编排及随附的 Python 读取和示例代码采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 许可。请限于非商业用途，注明作者、许可链接及所作修改。第三方素材和商标归属见 [LICENSE.md](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/LICENSE.md?status=1)。

[机器可读引用](https://www.modelscope.cn/datasets/McCarthy/M2Gaze/file/view/master/CITATION.cff?status=1) · [报告数据问题](https://github.com/Zixin-Ma/M2Gaze/issues)
