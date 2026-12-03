# 下载后的两种用法

在 GitHub 页面切换到 `feature/haojun` 再下载 ZIP 并解压，或克隆该分支。以下命令都从解压目录的根运行。[研究交接全文](../../docs/dataset_simulation/PROJECT_HANDOFF_2026-12-03.md) · [复验报告](../../reports/dataset_simulation/dw_window_replication_dec03.md) · [深谷请求结果](../../reports/dataset_simulation/dw_valley_preference_dec03.md)。

## 阅读和复算已发布的结果

需要 Python 3.9+ 标准库。校验程序逐项检查发布文件哈希和本地 Markdown 链接，然后从逐次表的旧、新设备电量重算每户的覆盖与节电。示例 R2/R3/R4 分别是 REFIT 实际房号 2/3/5。逐启动 ID 对应一次请求。图像为实测与方案的展示，CSV 为逐启动或逐供体派生量。

~~~sh
python handoff/2026-12-03/verify.py
python scripts/dsr1/dw_valley_offer_dec03.py runs/dsr1/dw_valley_preference_dec03/menu.csv R3_2014-10-28_14002 740
python scripts/dsr1/dw_valley_offer_dec03.py runs/dsr1/dw_valley_preference_dec03/menu.csv R3_2014-10-28_14002 180
~~~

两次查询分别返回可执行、最长深谷 740 秒，以及 unsupported。菜单在历史可得的供体上冻结。全部发布文件由 [manifest.json](manifest.json) 按仓库相对路径列出，manifest 自身由 Git 提交寻址。

## 需要从功率曲线重新运行时

在另一份独立副本中工作，保持目前的阅读版及 CSV 完整。原始 REFIT H5、逐采样实测/重组数组和模型留在原机器。通过数据发布者的获取流程或向本项目保管人申请同一版本；既有许可和访问条件仍适用。此次真实供体回放无需模型权重。历史神经实验另需各自协议记录的模型、冻结词表和训练池。文中“本机档案”给出未随本次发布分发的研究材料寻址信息。

1. 从受控备份按 [恢复文件及逐件 SHA-256](restore_files.json) 所列相对路径补齐，把干净副本和资产目录放在同一独立工作根下。运行 `python handoff/2026-12-03/verify.py --assets <资产目录>` 核对。原始输入需匹配既有 HDF5 转换、列类型和时间分区。
2. 代码在 Windows/Python 3.12.4 上运行，NumPy 1.26.4、pandas 2.2.2、SciPy 1.17.1、Matplotlib 3.11.1、PyTables 3.11.1、PyTorch 2.14.0+cpu。历史脚本的静态依赖导入跨越多个研究批次。若要精确复跑，优先使用原本机的已验证环境。原锁使用 Windows 分隔符，部分键包含原项目根 `D:\zhj\vscode\PSLG-NILM`。更换根目录时核对哈希后按相对路径映射这些键；保持锁原件，以免破坏上层锁的哈希。在独立机器复用相同绝对根可直接运行。
3. 在**独立运行根**先把下载版的整个 `runs/dsr1/dw_window_replication_dec03` 和 `runs/dsr1/dw_valley_preference_dec03` 复制到该根之外收藏，使两个固定输出路径在运行前均不存在。整理还原的是另存的运行副本。保持前置 `runs/dsr1/dw_window_pool_dec03/selection.csv`、冻结协议和补齐的历史数据在登记路径。依次运行以下入口。首个入口只读取 REFIT 训练区；本次发布验收只复算下载包的派生表和查询，完整 H5 回放需要上述受控材料。

~~~sh
python scripts/dsr1/dw_window_replication_dec03.py
python scripts/dsr1/dw_window_replication_report_dec03.py
python scripts/dsr1/dw_valley_preference_dec03.py
~~~

对照复算后逐次表的 activity 与 old/new 供体、Wh、平台起止误差和低谷秒数。归档的原冻结报告 SHA 与 CSV 数值是两种不同的身份，平台、逐行文本编码与换行符都会影响文件 SHA。

完整回放统一入口为 [replay.py](replay.py)。执行 `python handoff/2026-12-03/replay.py --help` 查看参数，直接运行会先列出缺少的私有输入及恢复说明。补齐并校验后，在上述隔离运行根用 `python handoff/2026-12-03/replay.py --run` 顺次调用三项回放入口。此次远端验收覆盖缺资产提示、源码导入和公开的逐启动复算。
