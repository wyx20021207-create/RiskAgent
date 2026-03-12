import os
import sys
import argparse

# ==========================================
# 1. 在导入 LightRAG 之前处理自定义参数
# ==========================================
# 这一步非常关键！LightRAG 会在导入时自动解析命令行参数。
# 如果我们在导入前不把自定义参数（--prompt-file）提取并从 sys.argv 中移除，
# LightRAG 就会报错说 "unrecognized arguments: --prompt-file"。

# 创建一个只解析我们自定义参数的解析器
parser = argparse.ArgumentParser(add_help=False)  # add_help=False 防止 -h 冲突
parser.add_argument("--prompt-file", type=str, help="指定包含自定义提示词的文本文件路径")

# 解析已知参数，剩下的参数（如 --port, --host）留给 LightRAG
args, remaining_argv = parser.parse_known_args()

# 获取用户指定的文件路径
prompt_file_path = args.prompt_file

# 修改 sys.argv，只保留 LightRAG 能识别的参数
# 这样后续导入 LightRAG 时，它就不会看到 --prompt-file 了
sys.argv = [sys.argv[0]] + remaining_argv

# ==========================================
# 2. 现在可以安全导入 LightRAG 模块了
# ==========================================
from lightrag.prompt import PROMPTS
from lightrag.api.lightrag_server import main

# ==========================================
# 3. 应用自定义提示词
# ==========================================
if prompt_file_path:
    if os.path.exists(prompt_file_path):
        print(f"📄 正在加载自定义提示词文件: {prompt_file_path}...", flush=True)
        try:
            with open(prompt_file_path, "r", encoding="utf-8") as f:
                custom_prompt_content = f.read()

            # 覆盖 rag_response 提示词
            PROMPTS["rag_response"] = custom_prompt_content

            print(f"✅ 成功！已使用 [{prompt_file_path}] 的内容覆盖系统提示词。", flush=True)
            print("-" * 50)
        except Exception as e:
            print(f"❌ 读取提示词文件失败: {e}", flush=True)
            sys.exit(1)
    else:
        print(f"❌ 错误: 找不到提示词文件: {prompt_file_path}", flush=True)
        sys.exit(1)
else:
    print("ℹ️ 未指定 --prompt-file，将使用 LightRAG 默认提示词。", flush=True)

# ==========================================
# 4. 启动服务器
# ==========================================
if __name__ == "__main__":
    main()


# python custom_lightrag_server_new.py --prompt-file prompts/prompt_new.txt
#
# **场景 B：使用另一个版本的提示词（例如测---版）**
# ```bash
# python custom_lightrag_server.py --prompt-file prompts/test_v2.txt --port 9622
#
# **场景 C：不使用自定义提示词（恢复 LightRAG 默认）**
# ```bash
# python custom_lightrag_server.py
#
# ### 总结
# 通过这种方式，代码逻辑和数据（提示词）完全解耦了。您无需每次修改 Python 代码，只需编辑或新建 `.txt` 文件，重启服务即可生效。这极大地提高了实验效率，也方便您进行 Prompt Engineering 的版本管理（比如把 `prompts/` 文件夹纳入 Git 管理）。