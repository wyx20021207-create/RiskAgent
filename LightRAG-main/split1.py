import pandas as pd
import os
import math


def split_csv_with_pandas(input_file, num_files=10):
    """
    使用pandas库将一个CSV文件分割成指定数量的小文件。

    :param input_file: 输入的CSV文件路径。
    :param num_files: 要分割成的小文件数量。
    """
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：文件 '{input_file}' 不存在。")
        return

    try:
        # 读取CSV文件
        print(f"正在读取源文件: {input_file} ...")
        df = pd.read_csv(input_file)

        total_rows = len(df)
        if total_rows == 0:
            print("文件为空，无需分割。")
            return

        # 计算每个小文件应包含的行数
        rows_per_file = math.ceil(total_rows / num_files)

        print(f"总行数: {total_rows}，将分割成 {num_files} 个文件，每个文件约 {rows_per_file} 行。")

        # 获取文件名和扩展名，用于生成新文件名
        base_name, extension = os.path.splitext(os.path.basename(input_file))

        # 开始分割文件
        for i in range(num_files):
            start_row = i * rows_per_file
            end_row = start_row + rows_per_file

            # 从DataFrame中切片出当前部分
            # df.iloc[start:end] 会选择从start_row到end_row-1的行
            chunk_df = df.iloc[start_row:end_row]

            # 如果切片结果为空，则说明所有行都已处理完毕
            if chunk_df.empty:
                break

            # 定义输出文件名，例如: original_part_1.csv
            output_file = f"{base_name}_part_{i + 1}{extension}"

            # 将切片后的数据保存到新的CSV文件
            # index=False 表示不将DataFrame的行索引写入到CSV文件中
            chunk_df.to_csv(output_file, index=False, encoding='utf-8-sig')

            print(f"已生成文件: {output_file}")

        print("\n分割完成！")

    except Exception as e:
        print(f"处理过程中发生错误: {e}")


# --- 主程序 ---
if __name__ == "__main__":
    # 在这里修改为您的大CSV文件名
    source_csv_file = r"D:\论文复现\LightRAG-main\YJXY_part_10.csv"

    # 调用函数执行分割
    split_csv_with_pandas(source_csv_file, 2)