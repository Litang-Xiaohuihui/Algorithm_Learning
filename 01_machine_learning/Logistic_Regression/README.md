#整体流程
`X = data[:,0:2]    y = data[:,2]`
X是data2.txt的前两列，也就是一个(118,2)的矩阵
```python
def mapFeature(X1,X2):
    degree = 2
    out = np.ones((X1.shape[0],1))
    for i in np.arange(1,degree+1):
        for j in range(i+1):
            temp = (X1**(i-j))*(X2**j)
            out = np.hstack((out,temp.reshape(-1,1)))
    return out
```
其中X1和X2在代码运行时，是X的第一列和第二列
`out = np.ones((X1.shape[0],1))`形成一个118*1的矩阵，也就是全是1的第一列
```python
for i in np.arange(1,degree+1):
        for j in range(i+1):
            temp = (X1**(i-j))*(X2**j)
```
循环之后temp = [[X1,x2,X1**2,X1X2,X2**2]],X1 X2都是列向量
`out = np.hstack((out,temp.reshape(-1,1)))`
将开始的一列1和temp拼在一起形成
out = [
    [1,X1,X2,X1**2,X1*X2,X2**2]
]
最后在主函数`LogisticRegression`中的`X = mapFeature(X[:,0],X[:,1])'将结果返回到X