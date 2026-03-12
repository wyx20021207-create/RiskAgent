"""
RAG 对比实验 - 一键运行完整实验流程

这个脚本会自动完成以下步骤：
1. 运行 10 次不使用 RAG 的查询
2. 运行 10 次使用 RAG 的查询
3. 对比分析两组结果

使用方法：
    python 运行完整rag对比实验.py
"""

import subprocess
import sys
import os


def run_script(script_name: str, description: str):
    """运行指定的 Python 脚本"""
    print("\n" + "="*80)
    print(f"🚀 {description}")
    print("="*80)

    script_path = f"自定义查询/{script_name}"

    if not os.path.exists(script_path):
        print(f"❌ 错误: 找不到脚本 {script_path}")
        return False

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True,
            capture_output=False,
            text=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 脚本执行失败: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  用户中断执行")
        return False


def main():
    print("="*80)
    print("RAG 对比实验 - 完整流程")
    print("="*80)
    print("\n本实验将完成以下步骤：")
    print("  1️⃣  运行 10 次不使用 RAG 的查询（bypass 模式）")
    print("  2️⃣  运行 10 次使用 RAG 的查询（hybrid 模式）")
    print("  3️⃣  对比分析两组结果的稳定性差异")
    print("\n预计耗时: 约 5-10 分钟（取决于服务器响应速度）")
    print("="*80)

    # 确认开始
    response = input("\n是否开始实验？(y/n): ").strip().lower()
    if response != 'y':
        print("实验已取消")
        return

    # 步骤 1: 运行不使用 RAG 的查询
    success_1 = run_script(
        "未使用rag进行打分.py",
        "步骤 1/3: 运行不使用 RAG 的查询（10次）"
    )

    if not success_1:
        print("\n❌ 步骤 1 失败，实验终止")
        return

    # 步骤 2: 运行使用 RAG 的查询
    success_2 = run_script(
        "使用rag进行打分.py",
        "步骤 2/3: 运行使用 RAG 的查询（10次）"
    )

    if not success_2:
        print("\n❌ 步骤 2 失败，实验终止")
        return

    # 步骤 3: 对比分析
    success_3 = run_script(
        "rag对比实验分析.py",
        "步骤 3/3: 对比分析两组结果"
    )

    if not success_3:
        print("\n❌ 步骤 3 失败")
        return

    # 完成总结
    print("\n" + "="*80)
    print("🎉 实验完成！")
    print("="*80)
    print("\n📁 结果文件位置：")
    print("  - 不使用 RAG 的结果: 自定义查询/output_不使用rag/")
    print("  - 使用 RAG 的结果:   自定义查询/output_使用rag/")
    print("\n💡 你可以随时运行对比分析脚本查看结果：")
    print("  python 自定义查询/rag对比实验分析.py")
    print("="*80)


if __name__ == "__main__":
    main()
