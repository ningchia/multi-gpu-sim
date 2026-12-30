# 在 sim1 裡我們使用snapshot來模擬同步的傳輸. 計算則是serialized. 
# 在 sim2 裡我們用四個 process 來模擬四顆 GPU. 另外, GPU與GPU間用socket連接來模擬一個傳輸的bandwidth造成的delay.
from __future__ import annotations

import json
import multiprocessing as mp
import socket
import struct
import threading
import time
from typing import Any


def _send_msg(sock: socket.socket, obj: dict[str, Any]) -> None:
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < n:
        data = sock.recv(n - len(chunks))
        if not data:
            return None
        chunks.extend(data)
    return bytes(chunks)


def _recv_msg(sock: socket.socket) -> dict[str, Any] | None:
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack("!I", hdr)
    body = _recv_exact(sock, length)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))


def _connect_with_retry(port: int, timeout: float = 10.0) -> socket.socket:
    deadline = time.monotonic() + timeout
    while True:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            s.connect(("127.0.0.1", port))
            return s
        except OSError:
            s.close()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"無法連線到 port {port}")
            time.sleep(0.02)


def gpu_worker(
    rank: int,
    world_size: int,
    ports: list[int],
    init_chunks: list[list[int]],
    bandwidth_bytes_per_sec: float,
    compute_delay_sec: float,
    result_queue: mp.Queue,
) -> None:
    n = world_size
    buf = [list(c) for c in init_chunks]
    contributors = [{rank} for _ in range(n)]
    all_gpus = list(range(n))

    # 環形拓撲：rank -> dst = (rank + 1) % n；上游來源為 src = (rank - 1) % n
    dst_rank = (rank + 1) % n

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", ports[rank]))
    server.listen(2)

    out_sock = _connect_with_retry(ports[dst_rank])
    in_sock, _ = server.accept()
    in_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    inbox: dict[tuple[str, int, int], dict[str, Any]] = {}
    inbox_cv = threading.Condition()
    stop_event = threading.Event()
    transfer_logs: list[str] = []

    def receiver_loop() -> None:
        while not stop_event.is_set():
            msg = _recv_msg(in_sock)
            if msg is None:
                break
            key = (msg["phase"], msg["step"], msg["chunk_idx"])
            with inbox_cv:
                inbox[key] = msg
                inbox_cv.notify_all()

    rx_thread = threading.Thread(target=receiver_loop, daemon=True)
    rx_thread.start()

    def wait_msg(phase: str, step: int, chunk_idx: int) -> dict[str, Any]:
        key = (phase, step, chunk_idx)
        with inbox_cv:
            while key not in inbox:
                inbox_cv.wait(timeout=0.1)
            return inbox.pop(key)

    def send_with_bw_delay(payload_obj: dict[str, Any]) -> None:
        encoded_len = len(json.dumps(payload_obj).encode("utf-8")) + 4
        delay = encoded_len / bandwidth_bytes_per_sec
        t0 = time.perf_counter()
        _send_msg(out_sock, payload_obj)
        elapsed = time.perf_counter() - t0
        if delay > elapsed:
            time.sleep(delay - elapsed)
        transfer_logs.append(
            f"GPU {rank} -> GPU {dst_rank} | {payload_obj['phase']} step={payload_obj['step']} "
            f"chunk={payload_obj['chunk_idx']} | {encoded_len}B | delay={delay*1000:.2f}ms"
        )

    t_start = time.perf_counter()

    # --- 階段一：Scatter-Reduce (共 N-1 步，邊交邊加) ---
    for step in range(1, n):
        send_chunk = (rank - (step - 1)) % n
        msg = {
            "phase": "scatter_reduce",
            "step": step,
            "src": rank,
            "chunk_idx": send_chunk,
            "payload": list(buf[send_chunk]),
            "contrib": sorted(contributors[send_chunk]),
        }
        tx_thread = threading.Thread(target=send_with_bw_delay, args=(msg,))
        tx_thread.start()

        incoming = wait_msg("scatter_reduce", step, send_chunk)
        tx_thread.join()

        # 模擬本地向量累加計算時間
        if compute_delay_sec > 0:
            time.sleep(compute_delay_sec)

        inc_payload = incoming["payload"]
        for j in range(len(buf[send_chunk])):
            buf[send_chunk][j] += inc_payload[j]
        contributors[send_chunk].update(incoming["contrib"])

    # --- 階段二：All-Gather (共 N-1 步，只抄、不加) ---
    for offset in range(1, n):
        step = (n - 1) + offset
        send_chunk = (rank + 1 - (offset - 1)) % n
        msg = {
            "phase": "all_gather",
            "step": step,
            "src": rank,
            "chunk_idx": send_chunk,
            "payload": list(buf[send_chunk]),
            "contrib": all_gpus,
        }
        tx_thread = threading.Thread(target=send_with_bw_delay, args=(msg,))
        tx_thread.start()

        incoming = wait_msg("all_gather", step, send_chunk)
        tx_thread.join()

        buf[send_chunk] = list(incoming["payload"])
        contributors[send_chunk] = set(incoming["contrib"])

    elapsed_total = time.perf_counter() - t_start

    stop_event.set()
    out_sock.shutdown(socket.SHUT_RDWR)
    out_sock.close()
    in_sock.close()
    server.close()
    rx_thread.join(timeout=1.0)

    result_queue.put({
        "rank": rank,
        "buf": buf,
        "elapsed_sec": elapsed_total,
        "logs": transfer_logs,
    })


def main() -> None:
    world_size = 4
    init_grads = [
        [[10], [20], [30], [40]],    # GPU 0
        [[1],  [2],  [3],  [4]],     # GPU 1
        [[100],[200],[300],[400]],   # GPU 2
        [[5],  [6],  [7],  [8]],     # GPU 3
    ]

    # 動態取得可用 loopback port，避免衝突
    ports: list[int] = []
    temp_sockets = []
    for _ in range(world_size):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])    # getsockname() 取得的data type 是 _RetAddress, 基本上是 (host, port)
        temp_sockets.append(s)
    for s in temp_sockets:
        s.close()

    # 故意設很低的模擬頻寬（例如 2 KB/s），讓 delay 明顯可觀測
    bandwidth_bps = 2048.0
    compute_delay_sec = 0.005

    ctx = mp.get_context("spawn")
    result_queue: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=gpu_worker,
            args=(
                rank,
                world_size,
                ports,
                init_grads[rank],
                bandwidth_bps,
                compute_delay_sec,
                result_queue,
            ),
        )
        for rank in range(world_size)
    ]

    for p in procs:
        p.start()

    results = [result_queue.get() for _ in range(world_size)]
    for p in procs:
        p.join()

    results.sort(key=lambda r: r["rank"])
    expected = [
        [sum(init_grads[g][k][0] for g in range(world_size))]
        for k in range(world_size)
    ]

    for r in results:
        print(f"GPU {r['rank']} | elapsed={r['elapsed_sec']*1000:.2f} ms | buf={r['buf']}")

    all_match = all(r["buf"] == expected for r in results)
    print(f"\n驗算結果：{'完全一致' if all_match else '有差異'}，期望值={expected}")


if __name__ == "__main__":
    main()