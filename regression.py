# 用随机数跑一个 OLS 回归
import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(42)  # 固定种子, 每次结果相同
n = 500

# 生成数据: y = 1 + 2*x1 - 0.5*x2 + 误差
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
e = rng.normal(size=n)
y = 1 + 2 * x1 - 0.5 * x2 + e

# 回归
X = sm.add_constant(np.column_stack([x1, x2]))
model = sm.OLS(y, X).fit()
print(model.summary(xname=["const", "x1", "x2"]))
