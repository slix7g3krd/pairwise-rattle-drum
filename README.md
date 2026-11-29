# pairwise-rattle-drum

## 领域

游戏、图形与多媒体

## 主题

拨浪鼓的撞击采样与双面耦合

## 说明

撞击按采样时刻调度、双面按同一子步耦合、摇角按采样级插值。

初始状态下 `av/rattle.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
