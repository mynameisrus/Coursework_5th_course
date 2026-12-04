import numpy as np
import Arikans_Coder as sut
import NR_reliability_sequence as reliableBits

if __name__ == "__main__":
    n = 3
    N = 2 ** n
    K = 4
    A = reliableBits.get_info_positions(N,K)

    data = sut.generate_data(K)
    code_blocks, G, x, data = sut.coder(n, A, data)

    print("Информационные биты:", data)
    print("Вектор u (code_blocks):", code_blocks)
    print("Матрица кодера G:")
    print(G)
    print("Закодированное слово x:", x)
    print("Длина:", len(x))