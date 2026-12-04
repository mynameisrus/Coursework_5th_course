import numpy as np

def generate_data (data_len):
    data = np.random.randint(0, 2, data_len)
    return data

def coder(n, A, data_for_coder):
    N = 2**n 
    K = len(A) #Количество информационных (полезных) битов - это размер массива их местополоежния в кодовых блоках по N битов
    code_blocks = np.zeros(N, dtype=int)
    for i, pos in enumerate(A):
        code_blocks[pos] = data_for_coder[i]

    F = np.array([[1, 0], [1, 1]])
    F_n = F
    B_n = np.arange(N)
    for i in range(len(B_n)):
        B_n[i] = int(format(i, f'0{n}b')[::-1], 2) #Матрица инвертириующая номер
    for i in range(n-1):
        F_n = np.kron(F_n,F)

    G = F_n[B_n, :]
    polar_code_data = code_blocks @ G % 2
    return code_blocks,G,polar_code_data,data_for_coder;