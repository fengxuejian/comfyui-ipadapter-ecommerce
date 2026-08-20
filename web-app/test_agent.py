import requests
import time
from pathlib import Path

uploads = list(Path("storage/uploads").glob("*"))
print("uploads:", len(uploads))
for u in uploads[:4]:
    print(" -", u.name, u.stat().st_size, "bytes")

ref = str(uploads[0])
prod = str(uploads[1])
r = requests.post(
    "http://127.0.0.1:8001/api/tasks",
    files={
        "ref_image": open(ref, "rb"),
        "product_image": open(prod, "rb"),
    },
)
print("CREATE:", r.status_code, r.json())
data = r.json()
task_id = data.get("task_id")
if not task_id:
    print("Failed to create task, exiting")
    exit(1)

for i in range(40):
    time.sleep(3)
    s = requests.get(f"http://127.0.0.1:8001/api/tasks/{task_id}")
    j = s.json()
    if s.status_code == 200:
        print(
            f"[{i*3}s] status={j.get('status')} progress={j.get('progress')} "
            f"result={j.get('result_url')} error={j.get('error')}"
        )
        if j.get("status") in ("succeeded", "failed"):
            break
    else:
        print(f"[{i*3}s] HTTP {s.status_code}: {j}")
        if s.status_code == 404:
            break
