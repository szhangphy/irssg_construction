# IRSSG

[English](README.md) | 简体中文

IRSSG 从磁结构识别自旋空间群（SSG），并根据 VASP 波函数或 Wannier 哈密顿量计算能带特征标，标记小群不可约共表示（coirrep）。本源码版还集成了 GMTQC，可计算兼容性关系（CR）、初等能带表示（EBR）和对称性指标（SI），也可在给定电子填充下判断材料的能带拓扑。

| 已有输入 | 命令 | 主要结果 |
| --- | --- | --- |
| 磁结构 | `irssg -ssg` | 群号、对称操作和对称化结构 |
| 非标准设置的磁结构 | `irssg -ssg --standardize` | 标准晶胞及变换记录 |
| VASP 波函数 | `irssg -pw` | 能带特征标和共表示标签 |
| Wannier 哈密顿量 | `irssg -wann` | 能带特征标和共表示标签 |
| 标准 SSG 群号 | `irssg --gmtqc` | CR、EBR、断开 EBR 和 SI 群 |
| 计算晶胞中的磁结构 | `irssg --tqc` | 按材料对称操作顺序生成的表示表 |
| 配套的表示表和波函数 | `irssg --at-filling` | 按 `OUTCAR` 中的电子数分类 |

无自旋轨道耦合（NSOC）时使用 SSG，有自旋轨道耦合（SOC）时使用磁空间群（MSG）。**群号决定的是 SI 群，不是材料占据带的 SI 值。**

## 安装

IRSSG 1.1.0rc1 面向 Linux x86-64。构建矩阵覆盖 CPython 3.8 至 3.15，
另设 3.13t、3.14t、3.15t 实验任务。可用 wheel 以 Actions 实测结果为准。
自由线程 ABI 不保证所有原生依赖均可关闭 GIL 运行。
Python 3.8 使用 SymPy 1.13.3 和从 1.14.0 移植的 Smith 分解（[许可](tqc/SYMPY-LICENSE.txt)）。
建议新用户使用仍在维护的 Python 版本。
从 Git 工作区或解压后的源码包安装前，准备 C 编译器、GNU Fortran、LAPACK 和 BLAS 开发库：

```bash
python -m venv ../irssg-env
source ../irssg-env/bin/activate
python -m pip install .
cd ..
irssg --integrated-help
irssg --character-capabilities
```

CPython 3.8、3.9 的旧版 phonopy 需要兼容的构建工具，上述安装命令改为
`PIP_CONSTRAINT="$PWD/build_support/legacy-constraints.txt" python -m pip install .`。
自由线程版改用 `PIP_PREFER_BINARY=1 python -m pip install "pymatgen==2024.10.3" .`，避免引入 orjson。
仅 3.13t 还需在命令末尾的 `.` 之前加 `"phonopy==4.15.0" "phonors==0.9.1"`，确保 Rust 绑定支持该 ABI。
3.15 或自由线程版需先准备 HDF5、OpenBLAS、libxml2 和 libxslt 开发库。
安装 wheel 时也要使用相应的依赖配置，将命令中的 `.` 换为 wheel 路径。

也可用 `python -m pip install /path/to/irssg-....whl` 安装 GitHub Actions
中与当前平台和 Python 版本匹配的 wheel。安装包包含原生可执行程序、Smith 动态库和对称性数据库，
无需手动解压或配置集群路径。请在源码树外通过 `irssg` 命令运行计算，以免导入源码目录中的同名模块。

如需 PAW 全电子特征标，请在仓库根目录执行 `python -m pip install -r requirements-paw.txt`，
安装 ASE 和固定版本的外部 PyVaspWfc。只安装 `all-electron` 扩展不包含后者。

可在仓库根目录运行以下命令，检查已安装的包。源码发行包不含大型算例，使用 `--quick` 只检查安装和数据：

```bash
python -I -B -m unittest discover -s tests -v
python -I -B tests/check_install.py --full
```

安装包不含用户历史计算表。旧数据如需补充原子基底，可通过 `IRSSG_ATOMIC_BASIS` 指定本地校验清单和数据所在目录；新算例通常直接生成 `tqc.data`。

## 运行原版算例

从[原版算例目录](https://github.com/zjwang11/IRSSG/tree/b6aba9ed7182d85a4e895b597c24446f93b4528b/examples) 下载压缩包。每个包都有 `ssg`、`pw` 和 `wann` 三个目录，分别存放输入 `input` 和参考输出 `output`。在 ZIP 所在目录用 Bash 执行，不需要重跑 VASP。

```bash
set -eu
name=KV2Se2O-collinear
work=$(mktemp -d)
python -m zipfile -e "$name.zip" "$work"
cd "$work/$name"

(cd ssg/input && irssg -ssg -c POSCAR > ssg.out)
(cd pw/input   && irssg -pw > irssg.out)
(cd wann/input && irssg -wann > irssg.out)

grep 'The SSG number' ssg/input/ssg.out
grep 'TOTAL END' pw/input/irssg.out wann/input/irssg.out
```

测试另一套算例时，将 `name` 改成 `Mn3Sn-coplanar`，重新从解压步骤开始。以上能带命令读取压缩包自带的 `ssg.data`。要核对从磁结构到能带表示的完整流程，继续在同一终端运行：

```bash
mkdir pw-new wann-new
cp ssg/input/ssg.data pw/input/OUTCAR pw/input/WAVECAR pw-new/
cp ssg/input/ssg.data wann/input/tbbox.in wann/input/*_hr.dat wann-new/
(cd pw-new   && irssg -pw > irssg.out)
(cd wann-new && irssg -wann > irssg.out)
```

| 材料 | 磁序 | 应识别的 SSG | 平面波 k 点数 | Wannier k 点数 |
| --- | --- | --- | ---: | ---: |
| KV₂Se₂O | 共线 | `123.1.2.7.L` | 2 | 2 |
| Mn₃Sn | 共面 | `194.1.6.1.P` | 4 | 4 |

`TOTAL END` 表示程序运行结束，`??` 表示该能带块仍未指认。原包参考输出中已有部分 `??`。KV₂Se₂O 的 X 点另有一处差别：旧版参考结果对自旋向下也用了自旋向上的相位。绕 z 轴纯自旋旋转 π 的自旋矩阵为 diag(−i,+i)，因此新版的自旋向下标签与旧参考不同。比较结果时应对齐 k 点、自旋通道、能带范围和各操作的特征标。这些是能带表示算例，不含完整的填充分类输入。

## 群识别与标准化

原版命令写入固定文件名，也可能复用当前目录里的操作表。请在干净的工作目录运行。

```bash
irssg -ssg -c POSCAR > ssg.out
```

支持磁性 `POSCAR` 和 `.mcif` 文件。磁性 `POSCAR` 在原子坐标后追加磁矩的三个笛卡尔分量，单位为 μB。例如，`Direct` 下的一行可以写为：

```text
0.838800  0.677600  0.250000    1.5000  2.5981  0.0000
```

只有前三列是分数坐标。省略后三列表示零磁矩。`--tolerance` 控制空间匹配容差，`--magtolerance` 控制磁矩匹配容差，本版默认值均为 `1e-4`。

| 命令或文件 | 用途 |
| --- | --- |
| `irssg -ssg -c POSCAR --identify-only` | 以 JSON 输出群号及识别检查结果。 |
| `irssg -ssg -c POSCAR --standardize` | 生成 `SPOSCAR`、`SPOSCAR.spinnorot` 和 `standardization.json`。 |
| `irssg -ssg -c SPOSCAR --identify-only` | 回读标准结构，核对群号。 |
| `ssg.out` | 普通 `-ssg` 命令重定向的输出，含群号、国际符号和操作。 |
| `ssg.data`、`msg.data` | 分别供 SSG 和 MSG 流程使用的二进制操作表。 |
| `POSCAR.symm` | 对称化结构，与变换到标准设置的 `SPOSCAR` 不同。 |

等价的 Hermann–Mauguin 设置（如 312、321）归入相同的点群类型。非晶体学自旋点群建议使用 Schoenflies 符号，以避免纯数字标签的歧义。

在纯识别或标准化时，可用 `--incar INCAR` 读取匹配的 NSOC 自洽前磁矩。更改晶胞或自旋基底后，不能把新基底下的操作表直接用于旧基底下的波函数。

## 能带共表示

| 模式 | 工作目录中的输入 |
| --- | --- |
| `-pw` | `OUTCAR`、`WAVECAR`，以及配套的 `ssg.data`（NSOC）或 `msg.data`（SOC）。 |
| `-wann` | `tbbox.in`、其中指定的哈密顿量文件，以及配套的操作表。 |

`-pw` 从 `OUTCAR` 读到 `LSORBIT = T` 时使用 MSG。SOC 的 Wannier 模型使用 `-wann -so`，在 `tbbox.in` 中设置 `soc = T`，并在新工作目录提供 `msg.data`。单个哈密顿量用 `hr_name`；共线上下自旋分开时，使用 `spinpol = True`、`hr_name_up` 和 `hr_name_dn`。轨道投影、自旋排序、晶格和 k 路径都应与模型一致。`tbbox.in` 的完整格式见[中文手册](https://github.com/zjwang11/IRSSG/blob/main/irssg_manual_zh.pdf)。

```bash
irssg -pw -nk 1 2 -nb 1 20 -tolE 0.001 > irssg.out
```

`-nk` 和 `-nb` 分别指定 k 点和能带序号，从 1 开始，包含两端。`-tolE` 是输出能带表示时的能量分组容差，单位为 eV，**不用于决定电子填充**。`-wann` 也支持这三个选项。

- `irssg.out`：重定向的屏幕输出，含小群、特征标表和能带表示标签。
- `fort.180`：各能带块在所列幺正操作下的特征标。
- `chart.dat`：小群和兼容性关系等信息。

平面波模式默认为 `--character-wavefunction pseudo`。`all-electron` 选项加入 PAW 单中心重叠修正，需要 `requirements-paw.txt` 中的依赖、受支持的旋量 `WAVECAR`、实际计算使用 `LREAL = F`，以及匹配的 `INCAR`、`POSCAR`、`POTCAR`。该选项不用于 Wannier 模型或标量 `ISPIN=2` 波函数。

### 旧版二进制操作表

在新的无 SOC 计算目录中放入旧版 `irssg.in`、`OUTCAR` 和 `WAVECAR`，
直接运行 `irssg -pw`，无需 `POSCAR`。`-wann` 配合原有的哈密顿量输入也支持该格式。
缺少 `ssg.data` 且没有显式传入结构参数时，程序读取以自旋空间群编号长度和编号开头的
旧版二进制流。校验通过后，仅在原始字节前补充 SSG 标记和母空间群编号，生成新的
`ssg.data`，不修改 `irssg.in`。已有 `ssg.data` 优先。旧文件格式异常时停止，
不会将其用作 SOC 的 MSG 操作表。

## 标准群的 GMTQC 计算

在源码和安装目录以外的工作目录中运行。计算目录和核验文件都要使用尚不存在的路径。

```bash
irssg --gmtqc catalogue --groups 123.1.2.7.L 194.1.6.1.P -j 1
irssg --gmtqc-check catalogue 123.1.2.7.L kv-check.json
irssg --gmtqc-check catalogue 194.1.6.1.P mn-check.json
```

批量计算时，可以把群号用空白分隔写入 `groups.txt`，用 `--list groups.txt` 代替 `--groups ...`。标准群计算对共线 SSG 只计算双值分支，对共面和非共面 SSG 计算单值及双值分支。这一范围不适用于能带命令。

正常退出后，检查 `catalogue/summary.json` 中的 `"complete": true`。上述两例在 `metrics.csv` 中的结果为：

| SSG | 分支 | d_CR | d_BR | SI 群 | EBR 数 | 断开 EBR 数 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `123.1.2.7.L` | 双值 | 27 | 27 | 0 | 64 | 0 |
| `194.1.6.1.P` | 双值 | 13 | 13 | 0 | 28 | 4 |
| `194.1.6.1.P` | 单值 | 13 | 13 | 0 | 28 | 4 |

这里的 `0` 表示 **SI 群平庸**。EBR 和分解结果以 `catalogue/physical/<SSG>/physical.json` 为准，原始诱导候选不等于最终 EBR 名单。不同的诱导来源可以对应同一个表示向量。字段说明见 [GMTQC 文档](irssg/engine/GMTQC/README.md)。

## 材料计算

### 1. 准备表示表

采用自洽前的磁结构，保留计算使用的基底。在仅含磁性 `POSCAR` 的新目录中运行：

```bash
irssg --tqc -c POSCAR --group-type double --workers 1 --no-web-json --output-dir tables
```

工作目录中会生成 SSG 和 MSG 的操作文件，表示表保存在 `tables/tqc.data`。生成取样文件时，NSOC 用 `KPOINTS.ssg`，SOC 用 `KPOINTS.msg`。不能用画能带的路径替代所需的取样点。即使群号相同，材料操作表中的表示序号也不一定等于标准群计算中的序号。

例如，两套算例的双值 SSG 分支均得到平庸 SI 群；相应的双值 MSG 分支中，KV₂Se₂O 得到 Z₂ × Z₄，Mn₃Sn 得到 Z₂ × Z₂。这是**群的结果**，不是两种材料的拓扑分类。

### 2. 按电子填充分类

使用同一计算分支的配套数据。最简单的目录结构为：

```text
case/
├── POSCAR
├── OUTCAR
├── EIGENVAL
├── WAVECAR
├── tqc.data
└── ssg.data          # SOC 时换成 msg.data
```

保持生成表示表时的自洽前操作顺序、自旋基底和晶胞。程序也可读取逐点保存的波函数，还会检查同级 `scf/` 和 `band/` 目录中的补充样本。不要在这些位置放入其他计算分支的结果。

```bash
irssg --at-filling case diagnosis
```

`diagnosis` 必须在 `case` 外且尚不存在。程序读取已有波函数，不启动 VASP。占据子空间的秩由 `NELECT` 决定；共线 `ISPIN=2` 数据合并两个自旋通道计数。可选参数 `--filling N` 仅校验 `N` 与 `NELECT` 是否相等，不能用来改填充。

能量用于排序。仅凭能量接近不能判为 ESFD。程序检查占据子空间在小群操作下是否闭合，包括反幺正操作。判为 ESFD 需要证明给定填充截断了受保护的简并块。如果完整共表示的维数可以组合出所需的秩，但实际占据投影仍无法核实，该点的证据就不充分。

读取 `diagnosis/classification.json`：

| 字段 | 含义 |
| --- | --- |
| `status` | 最终结果：`FEM`、`ESFD`、`ESM`、`SITM`、`Fragile`、`Conv./Trivial` 或 `Unresolved`。 |
| `spectral` | 单独考虑填充强制金属判据之前的结果。 |
| `requested_filling` | 实际采用的电子数。 |
| `standard_witnesses`、`extra_witnesses` | 在指定取样和补充取样中分别确认的填充截断证据数。 |
| `cr`、`SI`、`atomic` | 已执行相应步骤时的兼容性、指标值和原子分解结果。 |
| `grid_status`、`sampling_caveat` | 可用取样范围及其局限。 |

未计算不能当作 SI 为零，`Unresolved` 也不等于平庸。离散取样不能排除其他位置的交叉，也不能单凭这些结果确定简并的几何类型是点、线还是面。

对 NSOC，可以运行 `irssg --gmtqc-material case crosscheck`，在 `crosscheck/report.json` 中核对材料与标准群的 CR 秩、BR 秩和抽象 SI 群。该核对不建立不同基底的共表示标签或 SI 生成元之间的逐项对应。

## 引用

S. Zhang, Z. Song, Z. Fang, H. Weng and Z. Wang,
[IRSSG: An open-source software package for spin space groups](https://doi.org/10.1016/j.cpc.2026.110190),
*Computer Physics Communications* **326**, 110190 (2026).

GMTQC 理论框架见 [arXiv:2612.37788](https://arxiv.org/abs/2612.37788)。

## 许可协议

[GNU General Public License v3.0](LICENSE)。
