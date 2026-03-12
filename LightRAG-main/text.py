import os
import docx
from docx.shared import Pt
from docx.oxml.ns import qn

# --- 配置区：请修改您的文件名 ---

# 1. 输入的 TXT 代码文件名
INPUT_TXT_FILE = r"D:\桌面\软著申请\code\enterprise\extractedCode.txt"

# 2. 输出的 DOCX 文件名
OUTPUT_DOCX_FILE = "纯代码1.docx"


# --- 脚本核心代码 ---

def set_code_font(run):
    """为代码设置一个合适的等宽字体和大小"""
    font = run.font
    font.name = 'Courier New'  # 使用 Courier New 字体，适合代码
    font.size = Pt(9)
    # 确保中文字符（如注释）也能正确显示
    font.element.rPr.rFonts.set(qn('w:eastAsia'), 'Courier New')


def convert_txt_to_docx_plain():
    """
    读取TXT文件，将内容原样转换为DOCX文件，不添加行号。
    """
    # 检查输入文件是否存在
    if not os.path.exists(INPUT_TXT_FILE):
        print(f"错误：找不到输入文件 '{INPUT_TXT_FILE}'")
        return

    print(f"正在从 '{INPUT_TXT_FILE}' 读取代码...")
    with open(INPUT_TXT_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    print("正在创建 Word 文档...")
    doc = docx.Document()

    # 设置文档的默认样式，使代码格式更紧凑
    style = doc.styles['Normal']
    paragraph_format = style.paragraph_format
    paragraph_format.space_before = Pt(0)
    paragraph_format.space_after = Pt(0)
    paragraph_format.line_spacing = 1.0

    print("开始写入代码...")
    for code_line in lines:
        # 移除原始行尾的换行符，因为 add_paragraph 会自带段落结束符
        cleaned_line = code_line.rstrip('\n\r')

        # 将代码行添加到新段落中
        p = doc.add_paragraph()
        run = p.add_run(cleaned_line)

        # 为该行代码设置字体
        set_code_font(run)

    try:
        doc.save(OUTPUT_DOCX_FILE)
        print("\n转换成功！")
        print(f"文件已保存为 '{OUTPUT_DOCX_FILE}'。")
    except Exception as e:
        print(f"\n错误：保存文件失败。原因: {e}")


# --- 运行主程序 ---
if __name__ == "__main__":
    convert_txt_to_docx_plain()