
# 自动修复项目脚本
# 使用：放到项目根目录运行 python patch_project.py

from pathlib import Path
import re

app = Path("app.py")

if not app.exists():
    print("未找到 app.py，请把本文件放到项目根目录运行")
    exit()

text = app.read_text(encoding="utf-8")

# 删除“分析完成...”提示
text = re.sub(
    r"st\.(success|info|write)\([\"']分析完成.*?[\"']\)\n?",
    "",
    text
)

# 将 top_db 默认值改成20
text = text.replace(
    "value=35",
    "value=20"
)

# 删除 IPython 导入（如果还有）
text = text.replace(
    "from IPython.display import Audio\n",
    ""
)

app.write_text(text, encoding="utf-8")

print("修复完成：")
print("1. 删除分析完成提示框")
print("2. top_db默认35→20")
print("3. 删除IPython依赖")
