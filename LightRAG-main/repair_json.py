import os
import json
import shutil
from typing import Optional

# --- 配置 ---
# 设置你的 rag_storage 文件夹的路径
# 脚本会自动检测到它在 "D:\论文复现\LightRAG-main\rag_storage"
# 如果你的路径不同，请修改下面这行
STORAGE_DIRECTORY = "rag_storage"


# --- 配置结束 ---


def find_first_char(file_path: str) -> Optional[str]:
    """读取文件，找到第一个非空的字符，判断是 '{' 还是 '['。"""
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            stripped_line = line.strip()
            if stripped_line:
                return stripped_line[0]
    return None


def repair_json_file(file_path: str):
    """
    尝试检测、备份并修复一个损坏的 JSON 文件。
    """
    print(f"--- 正在检查文件: {os.path.basename(file_path)} ---")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            json.load(f)
        print("✅ 文件格式正确，无需修复。\n")
        return
    except json.JSONDecodeError as e:
        print(f"🚨 检测到文件损坏! 错误: {e}")

        # 1. 创建备份
        backup_path = file_path + ".bak"
        print(f"   -> 正在创建备份文件: {os.path.basename(backup_path)}")
        shutil.copy(file_path, backup_path)

        # 2. 尝试修复
        print(f"   -> 尝试自动修复...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # 确定根元素的类型 ('{' 或 '[')
            first_char = find_first_char(file_path)
            if not first_char or first_char not in ['{', '[']:
                print("❌ 修复失败: 无法确定JSON的根元素 (不是以 { 或 [ 开头).\n")
                return

            closing_char = '}' if first_char == '{' else ']'

            # 读取到错误行之前的内容
            # e.lineno 是从1开始的，所以切片时要-1
            content_to_keep = "".join(lines[:e.lineno - 1])

            # 移除末尾的空白字符和可能存在的逗号
            repaired_content = content_to_keep.rstrip().rstrip(',')

            # 添加正确的闭合括号
            repaired_content += f"\n{closing_char}\n"

            # 3. 写入修复后的内容
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(repaired_content)

            # 4. 验证修复
            print("   -> 正在验证修复结果...")
            with open(file_path, 'r', encoding='utf-8') as f:
                json.load(f)  # 如果这里不报错，说明修复成功

            print("✅ 文件修复成功!\n")

        except Exception as repair_error:
            print(f"❌ 修复过程中发生意外错误: {repair_error}")
            print("   -> 请从备份文件 .bak 中手动恢复，或删除 rag_storage 后重试。\n")


if __name__ == "__main__":
    if not os.path.isdir(STORAGE_DIRECTORY):
        print(f"错误: 文件夹 '{STORAGE_DIRECTORY}' 不存在。请确保脚本和该文件夹在同一目录下。")
    else:
        print(f"*** 开始扫描并修复 '{STORAGE_DIRECTORY}' 目录下的JSON文件 ***\n")
        for filename in os.listdir(STORAGE_DIRECTORY):
            if filename.endswith(".json"):
                full_path = os.path.join(STORAGE_DIRECTORY, filename)
                repair_json_file(full_path)
        print("*** 所有JSON文件检查完毕 ***")