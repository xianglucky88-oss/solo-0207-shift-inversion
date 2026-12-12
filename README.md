# solo-0207-shift-inversion

从各工作者的标注校准计数和无标注目标预测计数估计类别先验漂移。CPU 参考实现按预测类别与真实类别建立条件矩阵，在可辨识情况下反推目标先验。

## 最小示例

```python
from shift_inversion import Labels, Labeled, Unlabeled, collect, inspect

classes = Labels(('low', 'high'))
calibration = (Labeled('low', 'low', 80), Labeled('low', 'high', 20),
               Labeled('high', 'low', 10), Labeled('high', 'high', 90))
window = inspect(classes, [collect('source', classes, calibration),
                          collect('target', classes, predictions=(Unlabeled('low', 24), Unlabeled('high', 76)))])
print(window.estimate.target)
```

调用方提供同一固定模型的来源校准和目标预测。先按整数计数合并，再按真值列计算概率。类别顺序可跨工作者不同，类别词表必须相同。
结果区分样本缺失、不可辨识、高条件数、不相容观测与成功。不相容时保留诊断，避免输出伪先验。仅在成功时允许后验调整。
方法依赖类条件预测行为在两个总体间保持稳定。输出是点估计，无置信区间。

## 受约束的似然估计

```python
from shift_inversion import Labels, Labeled, Unlabeled, collect, fit_likelihood, merge

labels = Labels(('a', 'b'))
source = collect('source', labels, (Labeled('a', 'a', 80), Labeled('a', 'b', 20),
                                    Labeled('b', 'a', 20), Labeled('b', 'b', 80)))
target = collect('target', labels, predictions=(Unlabeled('a', 95), Unlabeled('b', 5)))
fit = fit_likelihood(merge(labels, [source, target]))
assert fit.status == 'ok' and fit.target == (1.0, 0.0)
```

`fit_likelihood` 在概率单纯形上最小化目标预测分布的交叉熵。在线性逆解超出单纯形时，仍可拟合可行的边界先验。每轮在两个类别之间转移概率质量，并在线搜索中保持可行。报告包含模型预测分布、交叉熵、对偶间隙和迭代次数。收敛后才以 `ok` 状态供后验调整复用。对偶间隙衡量这次优化的误差上界，采样不确定性仍需独立估计。

## Linux 验证

项目使用 CPython 3.11.2 标准库。从仓库根目录运行：

```sh
python3 --version
python3 -m unittest discover -s tests -v
```

也可在仓库根目录构建 Debian Bookworm 镜像并运行测试：

```sh
docker build -t solo-0207-shift-inversion .
docker run --rm solo-0207-shift-inversion
```
