"""诊断：为什么光照分析在生成流程中返回空。"""
from pathlib import Path
from app.services import agent_service

# 使用 storage/uploads 中最近的一张上传图
uploads = sorted(
    Path("storage/uploads").glob("*"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if not uploads:
    print("No uploads found")
    exit(1)

p = str(uploads[0])
print(f"Testing with: {p}")
print(f"File exists: {Path(p).exists()}")
print(f"File size: {Path(p).stat().st_size}")
print(f"File suffix: {Path(p).suffix}")

# 测试 _to_data_uri
from app.services.agent_service import _to_data_uri
try:
    uri = _to_data_uri(p)
    print(f"Data URI length: {len(uri)}")
    print(f"Data URI prefix: {uri[:80]}")
except Exception as e:
    print(f"_to_data_uri FAILED: {e}")

# 测试 analyze_lighting
result = agent_service.analyze_lighting(p)
if result is None:
    print("analyze_lighting returned None")
else:
    print(f"analyze_lighting returned ({len(result)} chars):")
    print(result[:500])
