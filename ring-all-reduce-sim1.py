from __future__ import annotations


def ring_all_reduce_sim(
    gradients: list[list[list[int]]],
    verbose: bool = True,
) -> list[list[list[int]]]:
    """
    模擬 Ring All-Reduce (in-place 風格的 chunks 陣列)。

    參數:
        gradients: shape (N, N, C)
            N = GPU 數量
            第 i 顆 GPU 的第 k 段梯度為 gradients[i][k] (長度 C 的向量)
    """
    n = len(gradients)
    # 複製一份避免改到外部輸入
    # 之所以不寫成 buf = [[chunk for chunk in gpu_chunks] for gpu_chunks in gradients] 是因為這樣只是複製了 list 
    # 的 reference, 內部的 chunk 還是指向原本的物件, 所以後續在 buf 裡面做 += 或 = 的動作時, 也會改到 gradients 裡面的內容, 
    # 這不是我們想要的.
    # 這個語法 list(iterable) 是一個 copy data 來創建新instance的動作 而不是只copy原本物件的ref, 這樣才能達成我們要的目的, 
    # 而這個語法 [chunk] 不只多加了一層list層級, 最終內容還是指向原本物件的ref. 這不是我們要的. 
    # orig = [10]
    # copied = list(orig)   # 新 list，內容是 10（同層級）
    # wrapped = [orig]      # 多一層 list，裡面存的是 orig 的 ref
    # copied[0] = 99        # orig 還是 [10]
    # wrapped[0][0] = 99    # orig 變成 [99]
    buf = [[list(chunk) for chunk in gpu_chunks] for gpu_chunks in gradients]   # buf: list[list[list[int]]]

    # 初始時，每顆 GPU 的每一段都已經包含自己原本的梯度貢獻
    contributors = [[{i} for _ in range(n)] for i in range(n)]  # 外層：4 顆 GPU, 內層：4 段梯度
    all_gpus = set(range(n))

    def add_vec(dst: list[int], src: list[int]) -> None:
        for j in range(len(dst)):
            dst[j] += src[j]

    def snapshot(step: int, phase: str, transfers: list[str]) -> None:
        if not verbose:
            return
        print(f"\n=== 第 {step}/{2 * (n - 1)} 步｜{phase} ===")
        for t in transfers:
            print(f"  {t}")
        for i in range(n):
            parts = []
            for k in range(n):
                tag = "DONE" if contributors[i][k] == all_gpus else f"{sorted(contributors[i][k])}"
                parts.append(f"[{k}:{buf[i][k]} {tag}]")    # [ 段idx: 梯度片段內容 貢獻者資訊 ]
            print(f"  GPU {i}: " + " ".join(parts))

    # --- 階段一：Scatter-Reduce (共 N-1 步，邊交邊加) ---
    for step in range(1, n):
        # 第 step 步時，GPU i 送出 chunk_idx = (i - (step - 1)) % n 到 GPU (i + 1) % n
        # step = 1 時，GPU 0 送出 chunk_idx = (0 - 1 + 1) % n = 0 到 GPU 1
        # step = 2 時，GPU 0 送出 chunk_idx = (0 - 2 + 1) % n = n-1 到 GPU 1
        # step = 3 時，GPU 0 送出 chunk_idx = (0 - 3 + 1) % n = n-2 到 GPU 1
        transfers = []
        updates = []
        for src in range(n):
            dst = (src + 1) % n
            chunk_idx = (src - (step - 1)) % n
            payload = list(buf[src][chunk_idx])                 # payload : list[int]
            # 不只payload要送，還要送出貢獻者資訊，因為 dst 需要知道這段梯度已經包含哪些 GPU 的貢獻
            src_contrib = set(contributors[src][chunk_idx])     
            updates.append((src, dst, chunk_idx, payload, src_contrib))
            transfers.append(f"GPU {src} --(段 {chunk_idx}, +=)--> GPU {dst}")

        for src, dst, chunk_idx, payload, src_contrib in updates:
            add_vec(buf[dst][chunk_idx], payload)
            contributors[dst][chunk_idx] |= src_contrib     # set union，將 src_contrib 加入 contributors[dst][chunk_idx]，表示這段梯度已經包含了 src 的貢獻

        snapshot(step, "Scatter-Reduce（邊交邊加）", transfers)

    # 到這邊為止, 
    # GPU 0 的 chunk_idx = 1 已經有了所有 GPU 的貢獻, 
    # GPU 1 的 chunk_idx = 2 已經有了所有 GPU 的貢獻, 
    # GPU 2 的 chunk_idx = 3 已經有了所有 GPU 的貢獻, 
    # GPU 3 的 chunk_idx = 0 已經有了所有 GPU 的貢獻.

    # --- 階段二：All-Gather (共 N-1 步，只抄、不加) ---
    # gpu i 在第 offset 步時，送出 chunk_idx = (i - (offset - 1)) % n 到 GPU (i + 1) % n，
    # 並從 GPU (i - 1) % n 收到 chunk_idx = (i + 1 - offset) % n
    # step 1 : gpu 0 送出 chunk_idx = (0 - (1 - 1)) % n = 0 到 GPU 1，從 GPU 3 收到 chunk_idx = (0 + 1 - 1) % n = 0 
    # step 2 : gpu 0 送出 chunk_idx = (0 - (2 - 1)) % n = n-1 到 GPU 1，從 GPU 3 收到 chunk_idx = (0 + 1 - 2) % n = n-1 
    # step 3 : gpu 0 送出 chunk_idx = (0 - (3 - 1)) % n = n-2 到 GPU 1，從 GPU 3 收到 chunk_idx = (0 + 1 - 3) % n = n-2 
    for offset in range(1, n):
        step = (n - 1) + offset
        transfers = []
        updates = []
        for src in range(n):
            dst = (src + 1) % n                         # next GPU
            chunk_idx = (src + 1 - (offset - 1)) % n    # chunk index : cpu_idx+1 -> cpu_idx+0 -> cpu_idx-1
            payload = list(buf[src][chunk_idx])
            updates.append((dst, chunk_idx, payload))
            transfers.append(f"GPU {src} --(段 {chunk_idx}, =抄寫)--> GPU {dst}")

        for dst, chunk_idx, payload in updates:
            buf[dst][chunk_idx] = payload
            contributors[dst][chunk_idx] = set(all_gpus)

        snapshot(step, "All-Gather（只抄、不加）", transfers)

    return buf


if __name__ == "__main__":
    init_grads = [
        [[10], [20], [30], [40]],   # GPU 0
        [[1],  [2],  [3],  [4]],    # GPU 1
        [[100],[200],[300],[400]],  # GPU 2
        [[5],  [6],  [7],  [8]],    # GPU 3
    ]

    result = ring_all_reduce_sim(init_grads, verbose=True)

    expected = [
        [sum(init_grads[g][k][0] for g in range(4))]
        for k in range(4)
    ]
    all_match = all(result[i] == expected for i in range(4))
    print(f"\n驗算結果：{'完全一致' if all_match else '有差異'}，期望值={expected}")

# 輸出 (調整空白對齊後)：
#=== 第 1/6 步｜Scatter-Reduce（邊交邊加） ===
#  GPU 0 --(段 0, +=)--> GPU 1
#  GPU 1 --(段 1, +=)--> GPU 2
#  GPU 2 --(段 2, +=)--> GPU 3
#  GPU 3 --(段 3, +=)--> GPU 0
#  GPU 0: [0:[10]  [0]]    [1:[20]  [0]]    [2:[30]  [0]]    [3:[48]  [0, 3]]
#  GPU 1: [0:[11]  [0, 1]] [1:[2]   [1]]    [2:[3]   [1]]    [3:[4]   [1]]
#  GPU 2: [0:[100] [2]]    [1:[202] [1, 2]] [2:[300] [2]]    [3:[400] [2]]
#  GPU 3: [0:[5]   [3]]    [1:[6]   [3]]    [2:[307] [2, 3]] [3:[8]   [3]]
#
#=== 第 2/6 步｜Scatter-Reduce（邊交邊加） ===
#  GPU 0 --(段 3, +=)--> GPU 1
#  GPU 1 --(段 0, +=)--> GPU 2
#  GPU 2 --(段 1, +=)--> GPU 3
#  GPU 3 --(段 2, +=)--> GPU 0
#  GPU 0: [0:[10]  [0]]       [1:[20]  [0]]       [2:[337] [0, 2, 3]] [3:[48]  [0, 3]]
#  GPU 1: [0:[11]  [0, 1]]    [1:[2]   [1]]       [2:[3]   [1]]       [3:[52]  [0, 1, 3]]
#  GPU 2: [0:[111] [0, 1, 2]] [1:[202] [1, 2]]    [2:[300] [2]]       [3:[400] [2]]
#  GPU 3: [0:[5]   [3]]       [1:[208] [1, 2, 3]] [2:[307] [2, 3]]    [3:[8]   [3]]
#
#=== 第 3/6 步｜Scatter-Reduce（邊交邊加） ===
#  GPU 0 --(段 2, +=)--> GPU 1
#  GPU 1 --(段 3, +=)--> GPU 2
#  GPU 2 --(段 0, +=)--> GPU 3
#  GPU 3 --(段 1, +=)--> GPU 0
#  GPU 0: [0:[10]  [0]]       [1:[228] DONE]      [2:[337] [0, 2, 3]] [3:[48]  [0, 3]]
#  GPU 1: [0:[11]  [0, 1]]    [1:[2]   [1]]       [2:[340] DONE]      [3:[52]  [0, 1, 3]]
#  GPU 2: [0:[111] [0, 1, 2]] [1:[202] [1, 2]]    [2:[300] [2]]       [3:[452] DONE]
#  GPU 3: [0:[116] DONE]      [1:[208] [1, 2, 3]] [2:[307] [2, 3]]    [3:[8]   [3]]
#
#=== 第 4/6 步｜All-Gather（只抄、不加） ===
#  GPU 0 --(段 1, =抄寫)--> GPU 1
#  GPU 1 --(段 2, =抄寫)--> GPU 2
#  GPU 2 --(段 3, =抄寫)--> GPU 3
#  GPU 3 --(段 0, =抄寫)--> GPU 0
#  GPU 0: [0:[116] DONE] [1:[228] DONE] [2:[337] [0, 2, 3]] [3:[48] [0, 3]]
#  GPU 1: [0:[11] [0, 1]] [1:[228] DONE] [2:[340] DONE] [3:[52] [0, 1, 3]]
#  GPU 2: [0:[111] [0, 1, 2]] [1:[202] [1, 2]] [2:[340] DONE] [3:[452] DONE]
#  GPU 3: [0:[116] DONE] [1:[208] [1, 2, 3]] [2:[307] [2, 3]] [3:[452] DONE]
#
#=== 第 5/6 步｜All-Gather（只抄、不加） ===
#  GPU 0 --(段 0, =抄寫)--> GPU 1
#  GPU 1 --(段 1, =抄寫)--> GPU 2
#  GPU 2 --(段 2, =抄寫)--> GPU 3
#  GPU 3 --(段 3, =抄寫)--> GPU 0
#  GPU 0: [0:[116] DONE] [1:[228] DONE] [2:[337] [0, 2, 3]] [3:[452] DONE]
#  GPU 1: [0:[116] DONE] [1:[228] DONE] [2:[340] DONE] [3:[52] [0, 1, 3]]
#  GPU 2: [0:[111] [0, 1, 2]] [1:[228] DONE] [2:[340] DONE] [3:[452] DONE]
#  GPU 3: [0:[116] DONE] [1:[208] [1, 2, 3]] [2:[340] DONE] [3:[452] DONE]
#
#=== 第 6/6 步｜All-Gather（只抄、不加） ===
#  GPU 0 --(段 3, =抄寫)--> GPU 1
#  GPU 1 --(段 0, =抄寫)--> GPU 2
#  GPU 2 --(段 1, =抄寫)--> GPU 3
#  GPU 3 --(段 2, =抄寫)--> GPU 0
#  GPU 0: [0:[116] DONE] [1:[228] DONE] [2:[340] DONE] [3:[452] DONE]
#  GPU 1: [0:[116] DONE] [1:[228] DONE] [2:[340] DONE] [3:[452] DONE]
#  GPU 2: [0:[116] DONE] [1:[228] DONE] [2:[340] DONE] [3:[452] DONE]
#  GPU 3: [0:[116] DONE] [1:[228] DONE] [2:[340] DONE] [3:[452] DONE]
#
#驗算結果：完全一致，期望值=[[116], [228], [340], [452]]