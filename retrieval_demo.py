"""
基于 LlamaIndex 的简单检索程序
"""
import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

# 设置 OpenAI API Key（使用环境变量或直接设置）
os.environ["OPENAI_API_KEY"] = "your-api-key-here"

# 配置嵌入模型和LLM
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.llm = OpenAI(model="gpt-3.5-turbo", temperature=0)


def create_index_from_directory(data_dir: str = "./data"):
    """从目录加载文档并创建索引"""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        print(f"请将文档放入 '{data_dir}' 目录中，然后重新运行程序。")
        return None

    documents = SimpleDirectoryReader(data_dir).load_data()
    if not documents:
        print(f"'{data_dir}' 目录中没有找到任何文档。")
        return None

    print(f"已加载 {len(documents)} 个文档，正在构建索引...")
    index = VectorStoreIndex.from_documents(documents)
    print("索引构建完成！")
    return index


def create_index_from_texts(texts: list[str]):
    """从文本列表创建索引"""
    from llama_index.core import Document

    documents = [Document(text=t) for t in texts]
    index = VectorStoreIndex.from_documents(documents)
    print(f"已从 {len(texts)} 条文本构建索引。")
    return index


def retrieve(index, query: str, top_k: int = 3):
    """执行检索"""
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)

    print(f"\n查询: {query}")
    print("-" * 50)
    for i, node in enumerate(nodes, 1):
        print(f"\n【结果 {i}】相似度: {node.score:.4f}")
        print(f"内容: {node.text[:200]}...")
    print("-" * 50)
    return nodes


def query_with_llm(index, query: str):
    """使用 LLM 进行查询（检索 + 生成回答）"""
    query_engine = index.as_query_engine()
    response = query_engine.query(query)
    print(f"\n查询: {query}")
    print(f"回答: {response}")
    return response


if __name__ == "__main__":
    # 示例 1：使用内置示例文本快速体验
    print("=" * 50)
    print("LlamaIndex 检索演示")
    print("=" * 50)

    sample_texts = [
        "LlamaIndex 是一个用于构建 LLM 应用的数据框架，它提供了数据连接、索引和查询接口。",
        "向量检索（Vector Retrieval）通过计算查询向量与文档向量之间的相似度来找到最相关的文档。",
        "LlamaIndex 支持多种索引类型，包括 VectorStoreIndex、SummaryIndex、KeywordTableIndex 等。",
        "嵌入模型（Embedding Model）将文本转换为高维向量，常用的有 OpenAI text-embedding-3-small。",
        "Python 是一门广泛使用的编程语言，在数据科学和人工智能领域非常流行。",
    ]

    # 先尝试从 data 目录加载，如果没有则使用示例数据
    index = create_index_from_directory("./data")
    if index is None:
        print("使用内置示例数据构建索引...")
        index = create_index_from_texts(sample_texts)

    # --- 阶段 1：纯检索（Retrieval）---
    print("\n>>> 纯检索演示（只返回相关文档，不做生成）")
    retrieve(index, "LlamaIndex 支持哪些索引类型？")

    # --- 阶段 2：RAG（检索 + 生成）---
    print("\n>>> RAG 演示（检索相关文档 + LLM 生成回答）")
    query_with_llm(index, "LlamaIndex 支持哪些索引类型？")
    query_with_llm(index, "什么是向量检索？")
