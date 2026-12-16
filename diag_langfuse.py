"""一次性诊断：确认 Langfuse SDK 能否把 trace 送到私有部署。"""
from dotenv import load_dotenv

load_dotenv()

import os

from langfuse import get_client, observe

print("=== 从 .env 加载到的凭证 ===")
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
    value = os.getenv(key)
    if key == "LANGFUSE_SECRET_KEY" and value:
        value = value[:8] + "..."
    print(f"{key} = {value}")

print("\n=== 连通性 auth_check ===")
lf = get_client()
try:
    print("auth_check =", lf.auth_check())
except Exception as exc:
    print("auth_check 异常:", repr(exc))


@observe(name="DIAG-HELLO")
def diag() -> str:
    return "hello from diag"


print("\n=== 生成一条测试 trace ===")
result = diag()
print("函数返回:", result)
lf.flush()
print("已 flush。去 Traces 页找名为 DIAG-HELLO 的 trace。")
