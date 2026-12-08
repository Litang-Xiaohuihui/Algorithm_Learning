# K-Means 聚类学习笔记

本项目使用 NumPy 手动实现 K-Means，包含两个示例：

1. 将 `data.mat` 中的二维数据分成 3 类。
2. 将 `bird.png` 的像素颜色聚成 16 类，实现图片颜色压缩。

## 一、`findClosestCentroids()`：寻找最近的聚类中心

函数定义：

```python
def findClosestCentroids(X, initial_centroids):
```

在二维数据聚类中，各变量的含义和形状如下：

| 变量 | 形状 | 含义 |
| --- | --- | --- |
| `X` | `(300, 2)` | 300 个二维数据点 |
| `initial_centroids` | `(3, 2)` | 3 个二维聚类中心 |
| `dis` | `(300, 3)` | 每个数据点到 3 个中心的距离 |
| `idx` | `(300,)` | 每个数据点所属的类别 |

代码中手动指定了 3 个初始聚类中心：

```python
initial_centroids = np.array([
    [3, 3],
    [6, 2],
    [8, 5],
])
```

因此：

```python
K = initial_centroids.shape[0]
```

得到 `K = 3`。

### 1. 距离矩阵 `dis`

```python
dis = np.zeros((m, K))
```

`dis[i, j]` 表示第 `i` 个数据点到第 `j` 个聚类中心的距离平方。

假设距离矩阵为：

```python
dis = np.array([
    [1.2, 2.5, 8.5],
    [2.3, 2.6, 5.9],
    [9.3, 4.3, 0.6],
])
```

每一行对应一个数据点，每一列对应一个聚类中心。

### 2. 找出每行的最小距离

```python
np.min(dis, axis=1)
```

`axis=1` 表示逐行计算，结果为：

```python
np.array([1.2, 2.3, 0.6])
```

它的形状为 `(3,)`。执行：

```python
np.min(dis, axis=1).reshape(-1, 1)
```

会将它转换为形状 `(3, 1)` 的列向量：

```python
np.array([
    [1.2],
    [2.3],
    [0.6],
])
```

这样就可以让每一行的最小值与 `dis` 对应的整行进行比较。

### 3. 找出最小距离所在的位置

```python
dummy, idx = np.where(
    dis == np.min(dis, axis=1).reshape(-1, 1)
)
```

比较结果为：

```python
np.array([
    [ True, False, False],
    [ True, False, False],
    [False, False,  True],
])
```

`np.where()` 返回最小值所在的行号和列号：

```python
dummy = np.array([0, 1, 2])
idx = np.array([0, 0, 2])
```

- `dummy`：数据点的行号。
- `idx`：最近中心的列号，也就是数据所属的类别。

因此：

```text
第 0 个数据点属于第 0 类
第 1 个数据点属于第 0 类
第 2 个数据点属于第 2 类
```

当前代码最终使用了更简洁的写法：

```python
return np.argmin(dis, axis=1)
```

`np.argmin()` 会直接返回每一行最小值所在的列号。因此，前面的 `np.where()` 结果没有被实际使用，可以删除。

## 二、`runKMeans()`：执行聚类迭代

函数定义：

```python
def runKMeans(X, initial_centroids, max_iters, plot_progress):
```

参数含义：

| 参数 | 含义 |
| --- | --- |
| `X` | 需要聚类的数据 |
| `initial_centroids` | 初始聚类中心 |
| `max_iters` | 最大迭代次数 |
| `plot_progress` | 是否绘制聚类中心的移动过程 |

对于 `data.mat` 中的数据：

```python
m, n = X.shape
K = initial_centroids.shape[0]
```

得到：

```text
m = 300：数据点数量
n = 2：每个数据点有两个特征
K = 3：聚类数量
```

代码首先创建类别数组：

```python
idx = np.zeros((m, 1))
```

此时 `idx` 是形状为 `(300, 1)` 的全零数组。进入循环后：

```python
idx = findClosestCentroids(X, centroids)
```

`idx` 会被替换为形状 `(300,)` 的一维数组，其中保存每个数据点所属的类别。

每次迭代执行两个核心步骤：

```python
idx = findClosestCentroids(X, centroids)
centroids = computerCentroids(X, idx, K)
```

1. 找出每个数据点距离最近的中心。
2. 根据分类结果重新计算聚类中心。

如果：

```python
plot_progress = True
```

程序还会绘制聚类中心的移动过程。

## 三、`computerCentroids()`：重新计算聚类中心

函数定义：

```python
def computerCentroids(X, idx, K):
```

首先创建保存新中心的数组：

```python
centroids = np.zeros((K, n))
```

在当前二维聚类示例中，它是形状为 `(3, 2)` 的全零数组。

核心代码为：

```python
for i in range(K):
    points = X[np.ravel(idx == i), :]
    centroids[i, :] = np.mean(points, axis=0)
```

假设：

```python
X = np.array([
    [15, 589],
    [263, 261],
    [15, 56],
])

idx = np.array([0, 0, 2])
```

当 `i = 0` 时：

```python
idx == i
```

结果为：

```python
np.array([True, True, False])
```

`np.ravel()` 会确保结果是一维布尔数组：

```python
np.ravel(idx == i)
```

然后通过布尔索引选出第 0 类的全部数据点：

```python
X[np.ravel(idx == i), :]
```

结果为：

```python
np.array([
    [15, 589],
    [263, 261],
])
```

最后对每一列求平均值：

```python
np.mean(points, axis=0)
```

得到新的第 0 个聚类中心：

```python
np.array([139, 425])
```

这里的 `idx` 已经是一维数组，因此也可以简写为：

```python
points = X[idx == i, :]
```

## 四、整体流程

K-Means 的完整执行过程可以概括为：

```text
选择初始聚类中心
        ↓
计算每个点到所有中心的距离
        ↓
把每个点分配给最近的中心
        ↓
计算每一类数据的平均值
        ↓
得到新的聚类中心
        ↓
重复以上步骤，直到达到最大迭代次数
```
