"""Wi-Fi 송수신 측정용 가상 클라이언트 (노트북)

    python wifi/client.py --server 192.168.0.10:8000 --out wifi/wifi_run_04.csv

조건(5개·10개)을 한 쌍으로 묶어 5·10 → 10·5 → 5·10 순서로 3회 반복한다.
한 번의 측정(라운드)은 다음과 같다.
  1. 클라이언트 k개를 스레드로 만들고 각자 서버와 HTTP/1.1 연결을 연다.
  2. 모든 스레드가 장벽(barrier)에서 동기화된 뒤 동시에 시작한다.
  3. 각 클라이언트는 GET /model 로 페이로드를 끝까지 내려받고,
     같은 연결로 같은 크기의 바이트열을 POST /update 로 올린다.
  4. 작업 제출 직전부터 모든 클라이언트가 업로드 완료 응답을 받을 때까지를
     노트북의 단조 시계(time.perf_counter)로 잰다.
결과 CSV 열: trial, clients, seconds, download_bytes, upload_bytes, payload_bytes_per_direction_per_client
download_bytes / upload_bytes 는 라운드 전체의 응용 계층 페이로드(HTTP 본문)이다.
"""
import argparse
import csv
import http.client
import threading
import time
from concurrent.futures import ThreadPoolExecutor

CHUNK = 1 << 20


def one_client(host, port, payload, barrier):
    conn = http.client.HTTPConnection(host, port, timeout=600)
    conn.connect()
    barrier.wait()
    conn.request("GET", "/model")
    resp = conn.getresponse()
    down = 0
    while True:
        data = resp.read(CHUNK)
        if not data:
            break
        down += len(data)
    conn.request("POST", "/update", body=bytes(payload),
                 headers={"Content-Type": "application/octet-stream", "Content-Length": str(payload)})
    resp = conn.getresponse()
    ok = resp.status == 200 and int(resp.read()) == payload
    conn.close()
    return down, payload if ok else 0


def run_round(host, port, k, payload):
    barrier = threading.Barrier(k + 1)
    with ThreadPoolExecutor(max_workers=k) as pool:
        futures = [pool.submit(one_client, host, port, payload, barrier) for _ in range(k)]
        t0 = time.perf_counter()          # 작업 제출 직전 (연결 준비 후 동시 시작)
        barrier.wait()
        results = [f.result() for f in futures]
        elapsed = time.perf_counter() - t0
    down = sum(r[0] for r in results)
    up = sum(r[1] for r in results)
    if down != k * payload or up != k * payload:
        raise RuntimeError(f"incomplete transfer: down={down}, up={up}, expected={k * payload}")
    return elapsed, down, up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="host:port")
    ap.add_argument("--payload", type=int, default=45_000_000)
    ap.add_argument("--order", default="5,10;10,5;5,10", help="반복별 실행 순서")
    ap.add_argument("--out", default="wifi/wifi_run.csv")
    args = ap.parse_args()
    host, port = args.server.rsplit(":", 1)
    rows = []
    for trial, pair in enumerate(args.order.split(";"), start=1):
        for k in map(int, pair.split(",")):
            sec, down, up = run_round(host, int(port), k, args.payload)
            print(f"trial {trial}  clients {k:2d}  {sec:.3f} s")
            rows.append([trial, k, f"{sec:.6f}", down, up, args.payload])
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "clients", "seconds", "download_bytes", "upload_bytes",
                    "payload_bytes_per_direction_per_client"])
        w.writerows(rows)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
