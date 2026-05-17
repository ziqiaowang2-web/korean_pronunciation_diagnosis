import os
import sys

def start_app():
    print("正在启动韩语发音诊断系统...")
    os.system(f"{sys.executable} -m streamlit run app.py")

if __name__ == '__main__':
    start_app()