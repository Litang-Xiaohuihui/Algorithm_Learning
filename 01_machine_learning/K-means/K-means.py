import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from scipy import io as spio
from scipy import misc  # 图片操作


def KMeans():
    """二维数据聚类过程演示"""
    print("聚类过程展示...\n")
    data = spio.loadmat("data.mat")
    data = data["X"]
    K = 3  # 总类数
    initial_centroids = np.array([[3, 3], [6, 2], [8, 5]])  # 初始化类中心
    max_iters = 10
    runKMeans(data, initial_centroids, max_iters, True)  # 执
    """图片压缩"""
    print("K-Means压缩图片\n")
    img_data = misc.imread("bird.png")  # 读取图片像素数据
    img_data = img_data / 255.0  # 像素值映
    img_size = img_data.shape
    X = img_data.reshape(
        img_size[0] * img_size[1], 3
    )  # 调整为N*3的矩阵，N是所有像素点个数
    K = 16
    max_iters = 25
    initial_centroids = kMeansInitCentroids(X, K)
    centroids, idx = runKMeans(X, initial_centroids, max_iters, True)
    print("\nK-Means运行结束\n")
    print("\n压缩图片...\n")
    idx = findClosestCentroids(X, centroids)
    x_recovered = centroids[idx, :]
    x_recovered = x_recovered.reshape(img_size[0], img_size[1], 3)

    print("绘制图片...\n")
    plt.subplot(1, 2, 1)
    plt.imshow(img_data)
    plt.title("原先图片")
    plt.subplot(1, 2, 2)
    plt.imshow(x_recovered)
    plt.title("压缩图像")
    plt.show()
    print("运行结束！")


# 聚类算法
def runKMeans(X, initial_centroids, max_iters, plot_progress):
    m, n = X.shape
    K = initial_centroids.shape[0]
    centroids = initial_centroids
    previous_centroids = centroids
    idx = np.zeros((m, 1))

    for i in range(max_iters):
        print(f"迭代次数: {i + 1}/{max_iters}")
        idx = findClosestCentroids(X, centroids)
        if plot_progress:
            plotProgresskMeans(X, centroids, previous_centroids, idx, K, i)
            previous_centroids = centroids
        centroids = computerCentroids(X, idx, K)
    return centroids, idx


# 找到每条数据距离哪个类中心最近
def findClosestCentroids(X, initial_centroids):
    m = X.shape[0]  # 数据条数
    K = initial_centroids.shape[0]  # 类的总数
    dis = np.zeros((m, K))
    idx = np.zeros((m, 1))

    """计算每个点到每个类中心的距离"""
    for i in range(m):
        for j in range(K):
            dis[i, j] = np.dot(
                (X[i, :] - initial_centroids[j, :]).reshape(1, -1),
                (X[i, :] - initial_centroids[j, :]).reshape(-1, 1),
            )
    dummy, idx = np.where(dis == np.min(dis, axis=1).reshape(-1, 1))
    return idx[0 : dis.shape[0]]


# 计算类中心
def computerCentroids(X, idx, K):
    n = X.shape[1]
    centroids = np.zeros((K, n))
    for i in range(K):
        centroids[i, :] = np.mean(X[np.ravel(idx == i), :], axis=0).reshape(
            1, -1
        )  # 索引要是一维的,axis=0为每一列，idx==i一次找出属于哪一类的，然后计算均值
    return centroids


# 画图聚类中心移动过程
def plotProgresskMeans(X, centroids, previous_centroids):
    plt.scatter(X[:, 0], X[:, 1])  # 原数据的散点图
    plt.plot(
        previous_centroids[:, 0],
        previous_centroids[:, 1],
        "rx",
        markersize=10,
        linewidth=2,
    )  # 上一次的类中心
    plt.plot(
        centroids[:, 0],
        centroids[:, 1],
        "rx",
        markersize=10,
        linewidth=2,
    )  # 当前的类中心
    for j in range(centroids.shape[0]):
        p1 = centroids[j, :]
        p2 = previous_centroids[j, :]
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], "->", linewidth=2.0)
    return plt


# 初始化聚类中心，随机选取K个点作为初始聚类中心
def kMeansInitCentroids(X, K):
    m = X.shape[0]
    m_arr = np.arange(m)
    np.random.shuffle(m_arr)
    centroids = np.zeros((K, X.shape[1]))
    for i in range(K):
        centroids[i, :] = X[m_arr[i], :]
    return centroids


if __name__ == "__main__":
    KMeans()
