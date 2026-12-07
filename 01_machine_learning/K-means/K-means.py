import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from scipy import io as spio
from scipy import misc  # 图片操作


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
