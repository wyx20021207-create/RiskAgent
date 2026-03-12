import numpy as np
import pandas as pd

# 1. 整理 10 次实验的原始数据 (根据您提供的文档数据)
# # 暴露层因子 (Exposure)
# data_exposure = {
#     "Elevation": [0.1041, 0.0618, 0.0978, 0.0530, 0.0535, 0.0809, 0.0978, 0.0995, 0.0958, 0.0659],
#     "Impervious_Surface": [0.2260, 0.2934, 0.2752, 0.2467, 0.1753, 0.2625, 0.2750, 0.2921, 0.4661, 0.2774],
#     "Vegetation": [0.4366, 0.1285, 0.2726, 0.1023, 0.2512, 0.2939, 0.2722, 0.3264, 0.1608, 0.0968],
#     "TWI": [0.2333, 0.5163, 0.3544, 0.5980, 0.5200, 0.3626, 0.3550, 0.2820, 0.2773, 0.5599]
# }

# # 脆弱层因子 (Vulnerability)
# data_vulnerability = {
#     "Population_Density": [0.7509, 0.7509, 0.7509, 0.7509, 0.7509, 0.3727, 0.7509, 0.4444, 0.6667, 0.7509],
#     "Road_Density": [0.2491, 0.2491, 0.2491, 0.2491, 0.2491, 0.6273, 0.2491, 0.5556, 0.3333, 0.2491]
# }
# 暴露层因子 (Exposure)
data_exposure = {
    "Elevation": [0.5586, 0.5867, 0.5484, 0.4627, 0.5876, 0.5586, 0.5586, 0.5586, 0.5395, 0.5586],
    "Impervious_Surface": [0.1218, 0.0720, 0.2556, 0.1629, 0.1483, 0.1218, 0.1218, 0.1218, 0.2491], 
    "Vegetation": [0.0565, 0.2177, 0.0513, 0.0473, 0.1891, 0.0565, 0.0565, 0.0565, 0.0483, 0.0565], 
    "TWI": [0.2631, 0.1237, 0.1448, 0.3272, 0.0750, 0.2631, 0.2631, 0.2631, 0.1630, 0.2631] 
}

# 脆弱层因子 (Vulnerability)
data_vulnerability = {
    "Population_Density": [0.8333, 0.8333, 0.8761, 0.8333, 0.8333, 0.8333, 0.8333, 0.8333, 0.8333, 0.8333], 
    "Road_Density": [0.1667, 0.1667, 0.1239, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667]
}

def calculate_stats(data_dict, layer_name):
    results = []
    for factor, weights in data_dict.items():
        mean = np.mean(weights)
        std = np.std(weights, ddof=1)  # 样本标准差
        cv = (std / mean) * 100 if mean != 0 else 0  # 变异系数 (%)
        
        results.append({
            "评价因子": factor,
            "均值 (Mean)": round(mean, 4),
            "标准差 (Std)": round(std, 4),
            "变异系数 (CV%)": f"{cv:.2f}%"
        })
    
    print(f"\n--- {layer_name} 统计分析结果 ---")
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    return df

# 2. 执行计算
calculate_stats(data_exposure, "暴露层 (Exposure)")
calculate_stats(data_vulnerability, "脆弱层 (Vulnerability)")