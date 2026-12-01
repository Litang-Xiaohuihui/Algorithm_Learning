
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from matplotlib.font_manager import FontProperties
font = FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
    )


def LogisticRegression():
    data = loadtxtAndcsv_data("data2.txt",",",np.float64)
    X = data[:,0:2]
    y = data[:,2]

    plot_data(X,y)
    X = mapFeature(X[:,0],X[:,1])
    initial_theta = np.zeros(X.shape[1])
    initial_lambda = 0.1

    J = costFunction(initial_theta,X,y,initial_lambda)

    print(J)
    result = optimize.fmin_bfgs(costFunction, initial_theta, fprime=gradient, args=(X,y,initial_lambda))
    p = predict(X, result)
    print('在训练集上的准确度为%f%%'%np.mean(np.float64(p==y)*100))
    X = data[:,0:-1]
    y = data[:,-1]   
    plotDecisionBoundary(result,X,y)


    #加载txt和csv文件
def loadtxtAndcsv_data(fileName,split,dataType):
    return np.loadtxt(fileName,delimiter=split,dtype=dataType)
#加载npy
def loadnpy_data(fileName):
    return np.load(fileName)
#显示二维图形
def plot_data(X,y):
    pos = np.where(y==1)
    neg = np.where(y==0)
    #作图
    plt.figure(figsize=(15,12))
    plt.plot(X[pos,0],X[pos,1],"ro")
    plt.plot(X[neg,0],X[neg,1],"bo")
    plt.title("两个类别的散点图",fontproperties=font)


#映射为多项式特征
def mapFeature(X1,X2):
    degree = 2
    out = np.ones((X1.shape[0],1))
    for i in np.arange(1,degree+1):
        for j in range(i+1):
            temp = (X1**(i-j))*(X2**j)
            out = np.hstack((out,temp.reshape(-1,1)))
    return out

#sigmoid函数
def sigmoid(z):
    return 1/(1+np.exp(-z))

#代价函数
def costFunction(initial_theta,X,y,initial_lambda):
    m = len(y)
    J = 0

    h = sigmoid(np.dot(X,initial_theta))
    theta1 = initial_theta.copy()
    theta1[0] = 0
    temp = np.dot(theta1.T, theta1)

    J = (-np.dot(np.transpose(y),np.log(h))-np.dot(np.transpose(1-y),np.log(1-h))+temp * initial_lambda/2)/m   # 正则化的代价方程
    return J

#计算梯度
def gradient(initial_theta,X,y,initial_lambda):
    m = len(y)
    grad = np.zeros((initial_theta.shape[0]))

    h = sigmoid(np.dot(X,initial_theta))
    theta1 = initial_theta.copy()
    theta1[0] = 0

    grad = np.dot(np.transpose(X),h-y)/m+initial_lambda*theta1/m   # 正则化的梯度方程
    return grad

#预测
def predict(X,theta):
    m = X.shape[0]
    p = np.zeros((m,1))
    p = sigmoid(np.dot(X,theta))

    for i in range(m):
        if p[i] >= 0.5:
            p[i] = 1
        else:
            p[i] = 0
    return p


#画决策边界
def plotDecisionBoundary(theta,X,y):
    pos = np.where(y==1)
    neg = np.where(y==0)
    #作图
    plt.figure(figsize=(15,12))
    plt.plot(X[pos,0],X[pos,1],"ro")
    plt.plot(X[neg,0],X[neg,1],"bo")
    plt.title("决策边界",fontproperties=font)

    u = np.linspace(-1,1.5,50)
    v = np.linspace(-1,1.5,50)

    z = np.zeros((len(u),len(v)))
    for i in range(len(u)):
        for j in range(len(v)):
            z[i,j] = np.dot(mapFeature(np.array([u[i]]),np.array([v[j]])),theta).item()    # 计算对应的值，需要map
    z = np.transpose(z)
    plt.contour(u,v,z,[0,0.01],linewidths=2)
    plt.show()

#测试逻辑回归函数
def testLogisticRegression():
    LogisticRegression()


if __name__ == "__main__":
    testLogisticRegression()