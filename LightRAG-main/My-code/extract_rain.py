# -*- coding: utf-8 -*-

import xarray as xr
import os

print("--- 开始处理脚本 ---")

# --- 1. 用户需要修改的参数 ---

# 您的文件路径，已经验证正确
netcdf_file_path = r"D:\CHM_PRE_0.1dg_19612022.nc"

# 定义输出文件的文件夹名称，脚本会自动创建
output_folder = 'Zhengzhou_Rain_Output'

# 郑州720事件的核心日期
start_date = '2021-07-20'
end_date = '2021-07-21'

# 设定一个比郑州范围稍大的经纬度矩形框
# !!! 这是根据诊断结果进行的唯一关键修改 !!!
# 因为纬度是升序的，所以slice也必须是从小到大
lat_range = slice(34.0, 35.5)  # <--- 已从 (35.5, 34.0) 修正为 (34.0, 35.5)
lon_range = slice(112.5, 114.5)  # 经度是升序，(小, 大) 的顺序是正确的

# 变量名，已经由诊断结果验证正确
time_var = 'time'
lat_var = 'latitude'
lon_var = 'longitude'
precip_var = 'pre'

# --- 2. 检查文件路径并创建输出文件夹 ---

if not os.path.exists(netcdf_file_path):
    print(f"错误：找不到文件 '{netcdf_file_path}'")
    exit()

if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"已创建输出文件夹: '{output_folder}'")

# --- 3. 读取数据并筛选 (核心步骤) ---

print(f"\n正在打开NetCDF文件: {netcdf_file_path}")
try:
    dataset = xr.open_dataset(netcdf_file_path)
    print("文件元数据读取成功！")
except Exception as e:
    print(f"打开文件时出错: {e}")
    exit()

print(f"\n正在筛选时间和空间范围...")
try:
    event_data = dataset.sel(
        {time_var: slice(start_date, end_date),
         lat_var: lat_range,
         lon_var: lon_range}
    )
    print("数据筛选成功！")
    print("筛选出的数据维度信息:")
    print(event_data)
except Exception as e:
    print(f"筛选数据时出错: {e}")
    exit()

# --- 4. 计算总降雨量并导出为 GeoTIFF ---

try:
    print(f"\n正在计算两日总降雨量...")
    total_precipitation = event_data[precip_var].sum(dim=time_var)
    total_precipitation = total_precipitation.rio.set_spatial_dims(x_dim=lon_var, y_dim=lat_var)
    total_precipitation.rio.write_crs("epsg:4326", inplace=True)

    output_total_filename = os.path.join(output_folder, 'zhengzhou_total_precip_2days.tif')
    total_precipitation.rio.to_raster(output_total_filename)
    print(f"成功导出两日总降雨量栅格: {output_total_filename}")

except Exception as e:
    print(f"计算或导出总降雨量时出错: {e}")

# --- 5. (可选) 分别导出每一天的降雨量 ---

print("\n正在分别导出每日降雨量...")
try:
    for i, time_slice in enumerate(event_data[time_var]):
        daily_data = event_data[precip_var].isel({time_var: i})

        date_str = str(time_slice.dt.strftime('%Y-%m-%d').values)
        output_daily_filename = os.path.join(output_folder, f'zhengzhou_precip_{date_str}.tif')

        daily_data = daily_data.rio.set_spatial_dims(x_dim=lon_var, y_dim=lat_var)
        daily_data.rio.write_crs("epsg:4326", inplace=True)
        daily_data.rio.to_raster(output_daily_filename)

        print(f"成功导出每日降雨栅格: {output_daily_filename}")

except Exception as e:
    print(f"导出每日降雨量时出错: {e}")

print("\n--- 所有处理已完成 ---")