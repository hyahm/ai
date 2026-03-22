from langgraph.graph import Graph, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
from file_operations import *

# 定义状态结构
class FileOperationState(BaseModel):
    operation: str = Field(description="要执行的文件操作类型")
    path: str = Field(description="文件或目录路径")
    content: Optional[str] = Field(default=None, description="文件内容")
    args: Optional[list] = Field(default=None, description="执行文件时的参数")
    result: Optional[Any] = Field(default=None, description="操作结果")
    error: Optional[str] = Field(default=None, description="错误信息")

# 创建文件操作节点
def create_directory_node(state: FileOperationState) -> FileOperationState:
    """创建目录节点"""
    try:
        result = create_directory(state.path)
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

def create_file_node(state: FileOperationState) -> FileOperationState:
    """创建文件节点"""
    try:
        result = create_file(state.path, state.content or "")
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

def read_file_node(state: FileOperationState) -> FileOperationState:
    """读取文件节点"""
    try:
        result = read_file(state.path)
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=None,
            error=str(e)
        )

def write_file_node(state: FileOperationState) -> FileOperationState:
    """写入文件节点"""
    try:
        result = write_file(state.path, state.content or "")
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

def append_file_node(state: FileOperationState) -> FileOperationState:
    """追加文件节点"""
    try:
        result = append_file(state.path, state.content or "")
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

def delete_file_node(state: FileOperationState) -> FileOperationState:
    """删除文件节点"""
    try:
        result = delete_file(state.path)
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

def delete_directory_node(state: FileOperationState) -> FileOperationState:
    """删除目录节点"""
    try:
        result = delete_directory(state.path)
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

def execute_file_node(state: FileOperationState) -> FileOperationState:
    """执行文件节点"""
    try:
        result = execute_file(state.path, state.args)
        return FileOperationState(
            **state.model_dump(),
            result=result,
            error=None
        )
    except Exception as e:
        return FileOperationState(
            **state.model_dump(),
            result=False,
            error=str(e)
        )

# 路由函数，根据操作类型选择对应的节点
def router(state: FileOperationState) -> str:
    """根据操作类型路由到对应的节点"""
    operation_map = {
        "create_directory": "create_directory",
        "create_file": "create_file",
        "read_file": "read_file",
        "write_file": "write_file",
        "append_file": "append_file",
        "delete_file": "delete_file",
        "delete_directory": "delete_directory",
        "execute_file": "execute_file"
    }
    return operation_map.get(state.operation, "end")

# 创建状态图
def create_file_operation_graph():
    """创建文件操作状态图"""
    workflow = StateGraph(FileOperationState)
    
    # 添加节点
    workflow.add_node("create_directory", create_directory_node)
    workflow.add_node("create_file", create_file_node)
    workflow.add_node("read_file", read_file_node)
    workflow.add_node("write_file", write_file_node)
    workflow.add_node("append_file", append_file_node)
    workflow.add_node("delete_file", delete_file_node)
    workflow.add_node("delete_directory", delete_directory_node)
    workflow.add_node("execute_file", execute_file_node)
    
    # 设置路由
    workflow.set_conditional_entry_point(router)
    
    # 设置所有节点的出口为结束
    for node in ["create_directory", "create_file", "read_file", "write_file", "append_file", "delete_file", "delete_directory", "execute_file"]:
        workflow.add_edge(node, "end")
    
    return workflow.compile()

# 测试函数
def test_langgraph_integration():
    """测试langgraph集成"""
    print("开始测试LangGraph文件操作集成...\n")
    
    # 创建图
    graph = create_file_operation_graph()
    
    # 测试创建目录
    print("1. 测试创建目录:")
    result = graph.invoke({
        "operation": "create_directory",
        "path": "langgraph_test"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    # 测试创建文件
    print("2. 测试创建文件:")
    result = graph.invoke({
        "operation": "create_file",
        "path": "langgraph_test/test.txt",
        "content": "Hello from LangGraph!"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    # 测试读取文件
    print("3. 测试读取文件:")
    result = graph.invoke({
        "operation": "read_file",
        "path": "langgraph_test/test.txt"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    # 测试写入文件
    print("4. 测试写入文件:")
    result = graph.invoke({
        "operation": "write_file",
        "path": "langgraph_test/test.txt",
        "content": "Updated content from LangGraph!"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    # 测试读取更新后的文件
    print("5. 测试读取更新后的文件:")
    result = graph.invoke({
        "operation": "read_file",
        "path": "langgraph_test/test.txt"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    # 测试创建并执行Python文件
    print("6. 测试创建并执行Python文件:")
    result = graph.invoke({
        "operation": "create_file",
        "path": "langgraph_test/script.py",
        "content": "print('Hello from LangGraph script!')"
    })
    print(f"创建文件结果: {result.result}")
    
    result = graph.invoke({
        "operation": "execute_file",
        "path": "langgraph_test/script.py"
    })
    print(f"执行文件结果: {result.result}")
    print()
    
    # 测试删除文件
    print("7. 测试删除文件:")
    result = graph.invoke({
        "operation": "delete_file",
        "path": "langgraph_test/test.txt"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    # 测试删除目录
    print("8. 测试删除目录:")
    result = graph.invoke({
        "operation": "delete_directory",
        "path": "langgraph_test"
    })
    print(f"结果: {result.result}")
    print(f"错误: {result.error}")
    print()
    
    print("所有测试完成！")

if __name__ == "__main__":
    test_langgraph_integration()
