from file_operations import *
import os

# 测试目录和文件路径
test_dir = "test_directory"
test_file = os.path.join(test_dir, "test.txt")
test_py_file = os.path.join(test_dir, "test_script.py")

def test_all_operations():
    print("开始测试文件操作...\n")
    
    # 1. 测试创建目录
    print("1. 测试创建目录:")
    result = create_directory(test_dir)
    print(f"创建目录结果: {result}")
    print(f"目录是否存在: {os.path.exists(test_dir)}")
    print()
    
    # 2. 测试创建文件
    print("2. 测试创建文件:")
    content = "Hello, World!"
    result = create_file(test_file, content)
    print(f"创建文件结果: {result}")
    print(f"文件是否存在: {os.path.exists(test_file)}")
    print()
    
    # 3. 测试读取文件
    print("3. 测试读取文件:")
    file_content = read_file(test_file)
    print(f"读取文件结果: {file_content}")
    print(f"内容是否正确: {file_content == content}")
    print()
    
    # 4. 测试写入文件（覆盖）
    print("4. 测试写入文件（覆盖）:")
    new_content = "Hello, Python!"
    result = write_file(test_file, new_content)
    print(f"写入文件结果: {result}")
    file_content = read_file(test_file)
    print(f"新内容: {file_content}")
    print(f"内容是否正确: {file_content == new_content}")
    print()
    
    # 5. 测试追加文件
    print("5. 测试追加文件:")
    append_content = "\nAppend test"
    result = append_file(test_file, append_content)
    print(f"追加文件结果: {result}")
    file_content = read_file(test_file)
    print(f"追加后内容: {file_content}")
    print(f"内容是否正确: {file_content == new_content + append_content}")
    print()
    
    # 6. 测试创建并执行Python文件
    print("6. 测试创建并执行Python文件:")
    script_content = "print('Hello from test script!')"
    result = create_file(test_py_file, script_content)
    print(f"创建Python文件结果: {result}")
    result = execute_file(test_py_file)
    print(f"执行Python文件结果: {result}")
    print()
    
    # 7. 测试删除文件
    print("7. 测试删除文件:")
    result = delete_file(test_file)
    print(f"删除文件结果: {result}")
    print(f"文件是否存在: {os.path.exists(test_file)}")
    print()
    
    # 8. 测试删除目录
    print("8. 测试删除目录:")
    result = delete_directory(test_dir)
    print(f"删除目录结果: {result}")
    print(f"目录是否存在: {os.path.exists(test_dir)}")
    print()
    
    print("所有测试完成！")

if __name__ == "__main__":
    test_all_operations()
