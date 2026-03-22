import os
import shutil
import subprocess

def create_directory(path):
    """创建目录，如果目录已存在则不操作"""
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as e:
        print(f"创建目录失败: {e}")
        return False

def create_file(path, content=""):
    """创建文件，如果文件已存在则覆盖"""
    try:
        # 确保父目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return True
    except Exception as e:
        print(f"创建文件失败: {e}")
        return False

def read_file(path):
    """读取文件内容"""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None

def write_file(path, content):
    """写入文件内容（覆盖模式）"""
    try:
        # 确保父目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return True
    except Exception as e:
        print(f"写入文件失败: {e}")
        return False

def append_file(path, content):
    """追加内容到文件"""
    try:
        # 确保父目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(content)
        return True
    except Exception as e:
        print(f"追加文件失败: {e}")
        return False

def delete_file(path):
    """删除文件"""
    try:
        if os.path.exists(path) and os.path.isfile(path):
            os.remove(path)
            return True
        else:
            print(f"文件不存在: {path}")
            return False
    except Exception as e:
        print(f"删除文件失败: {e}")
        return False

def delete_directory(path):
    """删除目录"""
    try:
        if os.path.exists(path) and os.path.isdir(path):
            shutil.rmtree(path)
            return True
        else:
            print(f"目录不存在: {path}")
            return False
    except Exception as e:
        print(f"删除目录失败: {e}")
        return False

def execute_file(path, args=None):
    """执行文件"""
    try:
        if not os.path.exists(path):
            print(f"文件不存在: {path}")
            return False
        
        # 根据文件类型执行
        if path.endswith('.py'):
            cmd = ['python', path]
        else:
            # 对于其他可执行文件，直接执行
            if os.name == 'nt':  # Windows
                cmd = [path]
            else:  # Linux/Mac
                cmd = ['chmod', '+x', path]
                subprocess.run(cmd, check=True)
                cmd = [path]
        
        if args:
            cmd.extend(args)
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(f"执行输出: {result.stdout}")
        if result.stderr:
            print(f"执行错误: {result.stderr}")
        return result.returncode == 0
    except Exception as e:
        print(f"执行文件失败: {e}")
        return False
