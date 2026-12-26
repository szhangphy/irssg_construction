# GMTQC：群级计算、位点表示核名和独立复核

本目录的 SHA256SUMS 用于校验安装后的求解器和数据。计算不读论文。单值不含共线群。程序包内没有论文数据或预置分类。
推荐从安装后的 irssg 命令运行。下面的开发命令从已安装的 engine 目录执行，输出目录应改为包外的绝对路径。
只从可信来源加载 pickle。每次都指定尚不存在的输出路径，保持断言开启。

    python -B GMTQC/verify.py
    python -B GMTQC/checks.py
    python -B GMTQC/run.py ../new_calculation --list GMTQC/tests/all.txt -j 1
    python -B inspect_group.py ../new_calculation GROUP_NUMBER ../new_group_report.json

将 GROUP_NUMBER 替换为输入清单内的完整编号。单独跑几个群时将 --list GMTQC/tests/all.txt 改为 --groups 后接群号。
--all 不是本批样本，表示整个数据库。输出包含中间矩阵，运行前检查磁盘容量。详细来源见 GMTQC/PROVENANCE.json。
当前入口是 GMTQC/run.py；legacy 的路径显示程序没有用来生成本次 CR，也不要用它重新生成本次 CR。

## 求解与核验

- 从原始群操作重新构造每个仿射 k 族的投影小群表示。用原胞倒格矢为整数单位，按逐点作用分解星。
  对每个 hX 包含于 Y 的关联，求出整数 G 使 hX-G 在 Y 的选定提升内。每个整数法向量 n 要满足 n·G=n·(hX₀-Y₀)。
  两个解的差属于整周期格，逐生成元加入周期置换约束。若操作把 X 映回自身，不要求逐个标签固定，要求总重数向量不变。
  所有约束都在求核之前由群作用生成，不由 EBR 秩、SI 或任何期望答案决定。
- 小群限制同时计入反幺正共轭、自旋提升的中心符号和布洛赫平移相位。逐行检查特征标重建、非负整数重数和维数。
  所有诱导列必须在整数兼容格内；保留完整变量检查正性和最细分解。
- inspect_group.py 只读现有计算，利用相同的原始诱导列和 EBR 源做独立格复核，并在标准 SPG 操作下按特征标重新核名。
  标准编号来自 matcher/standard_groups.json；本地行号不是标准编号。共线项的 standard_row 仅为有限子群编号，
  不给出连续自旋群的网页编号。对共面与非共面项，standard_row 为相应标准有限位点群的表示行号。
- 单独的站点名称和物理分类相互独立。核验通过是对输入与所测群的检查，不是全库正确性的证明。
