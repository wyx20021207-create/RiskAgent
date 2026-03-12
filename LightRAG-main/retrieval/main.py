# your_project/retrieval/main_batch.py
import json
from expert_retriever import UrbanWaterloggingExpertRetriever

def run_batch_mode(input_path: str, output_path: str):
    """批处理模式：从输入文件读取文本，生成分析结果并写入输出文件。"""
    STORAGE_DIRECTORY = r"D:\论文复现\LightRAG-main\rag_storage"

    # 初始化专家检索器
    try:
        retriever = UrbanWaterloggingExpertRetriever(storage_path=STORAGE_DIRECTORY)
    except Exception as e:
        print(f"初始化失败: {e}")
        return

    # 读取输入文件
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            user_input = f.read().strip()
        if not user_input:
            print("输入文件为空，未执行分析。")
            return
    except FileNotFoundError:
        print(f"找不到输入文件: {input_path}")
        return

    # 调用 analyze 方法执行核心分析
    print(f"\n>>> 正在分析文件: {input_path}")
    try:
        analysis_result = retriever.analyze(query=user_input)
    except Exception as e:
        print(f"\nERROR: 调用 analyze 时出错: {e}")
        analysis_result = {"error": str(e)}

    # 将结果写入输出文件
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(analysis_result, f, indent=2, ensure_ascii=False)
        print(f"分析完成，结果已保存至: {output_path}")
    except Exception as e:
        print(f"写入输出文件失败: {e}")


if __name__ == "__main__":
    # 设置输入与输出路径
    input_file = "input.txt"     # 输入灾害场景描述文件
    output_file = "output.json"  # 输出文件，可改成 output.txt

    run_batch_mode(input_file, output_file)
