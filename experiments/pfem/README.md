# PFEM随机孔洞弹性板：缩小实验

使用[作者公开仓库](https://github.com/yizheng-wang/PFEM)的原始模型、势能损失、数据生成器与CG求解函数，固定提交`00a357ddc95ff9ebed1ce3793997d98ab30785ab`。本目录的代码负责固定配置、运行作者入口及记录评价，不改写作者模型或训练损失。

## 范围

网格40×40，32个训练几何与8个独立测试几何；模型3层、128隐藏维、8头、64个token，Adam学习率0.002，训练500轮。作者脚本默认采用200×200网格和1000/300训练测试划分。这里只重跑一个缩小二维实验，不代表复现论文的完整表格，也未验证网格收敛。

主预测指标为x向位移的相对L2误差，与作者训练脚本对应。同时报告y向及整体位移误差。热启动比较固定同一个离散问题、同一个作者CG函数，改变的只有初始解。作者的`tol`传给SciPy的`atol`；相对容差仍为SciPy默认`rtol=1e-5`。本实验预先固定`atol=1e-3`和`1e-6`，另算真实相对二范数残差。平均迭代次数比不能直接解释为端到端运行时间加速比。

## 复跑

以下命令从本目录执行，适用于本次Windows、Python 3.10、CUDA环境。首次GPU依赖下载约2.9 GB。本次实际使用独立环境，保留原有Python环境；完整包版本记录在`results/environment_packages.json`。

```powershell
git clone https://github.com/yizheng-wang/PFEM.git upstream
git -C upstream checkout 00a357ddc95ff9ebed1ce3793997d98ab30785ab
python -m venv .venv
& .venv/Scripts/python.exe -m pip install -r requirements.txt
$env:MPLBACKEND = 'Agg'
& .venv/Scripts/python.exe generate_small.py
& .venv/Scripts/python.exe verify_physics.py
& .venv/Scripts/python.exe run_training.py
& .venv/Scripts/python.exe evaluate_small.py
```

本机若Git直连失败，可在单条命令加入`-c http.proxy=http://127.0.0.1:7897`；该代理地址只对应本机已启用的设置，不是通用要求。GPU构建选择依据[PyTorch官方Blackwell支持说明](https://pytorch.org/blog/pytorch-2-7/)。

## 检查与输出

- `results/config.json`：数据划分、预定配置、数据SHA-256和作者提交。
- `results/physics_check.json`：势能、梯度与独立装配的刚度矩阵一致性检查。
- `results/training.log`和`training_metrics.json`：完整训练日志及逐25轮测试记录。
- `results/training_run.json`：GPU、版本、运行命令和离线训练用时。
- `results/model.pt`：第500轮的最终模型；不按测试误差挑最佳检查点。
- `results/evaluation.json`：8个独立几何、两个预定容差下的误差、残差、迭代次数与计时。
- `results/iterations.png`和`prediction.png`：全测试集的迭代次数比较，以及预先选定的测试种子32的场图与收敛曲线。

计时中，作者FEM函数包含刚度装配和CG迭代，网络热启动流程再加同步GPU预测时间；离线训练时间单列。参考解只参与评价，不进入物理训练损失。数据与上游仓库可通过上述命令重建，未纳入Git；当前是否完成以及实际结果以[阶段记录](../../docs/worklog/03-PFEM部分实验复现.md)为准。
