# 用 PyStata 在随机数据上运行 reghdfe
import numpy as np
import pandas as pd
import stata_setup


def main():
    # 连接本机的 Stata/MP
    stata_setup.config("/Applications/Stata", "mp", splash=False)
    from pystata import stata

    rng = np.random.default_rng(42)
    n = 500

    # 生成数据：y = 1 + 2*x1 - 0.5*x2 + 误差
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    error = rng.normal(size=n)
    y = 1 + 2 * x1 - 0.5 * x2 + error

    # 保留原来的 OLS 设定，不吸收固定效应
    data = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    stata.pdataframe_to_data(data)
    stata.run("reghdfe y x1 x2")


if __name__ == "__main__":
    main()
