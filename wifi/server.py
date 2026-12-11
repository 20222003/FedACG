"""Wi-Fi 송수신 측정용 HTTP/1.1 서버 (PC, 게이트웨이 역할)

    python wifi/server.py --host 0.0.0.0 --port 8000 --payload 45000000

  GET  /model   : 클라이언트당 페이로드 크기의 바이트열(0으로 채움)을 내려보낸다 (모델 배포).
  POST /update  : 본문을 끝까지 수신한 뒤 받은 바이트 수를 응답한다 (갱신 결과 업로드).
연결은 HTTP/1.1 keep-alive로 유지되어, 클라이언트 하나가 같은 연결로 다운로드와 업로드를 수행한다.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHUNK = 1 << 20  # 1 MiB


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    payload = 45_000_000
    zeros = bytes(CHUNK)

    def do_GET(self):
        if self.path != "/model":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(self.payload))
        self.end_headers()
        left = self.payload
        while left > 0:
            n = min(left, CHUNK)
            self.wfile.write(self.zeros[:n])
            left -= n

    def do_POST(self):
        if self.path != "/update":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        got = 0
        while got < length:
            data = self.rfile.read(min(CHUNK, length - got))
            if not data:
                break
            got += len(data)
        body = str(got).encode()
        self.send_response(200 if got == length else 400)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # 측정 중 콘솔 출력 최소화
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--payload", type=int, default=45_000_000, help="클라이언트당 방향별 바이트 수")
    args = ap.parse_args()
    Handler.payload = args.payload
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"serving on {args.host}:{args.port}, payload {args.payload} B per direction per client")
    server.serve_forever()


if __name__ == "__main__":
    main()
