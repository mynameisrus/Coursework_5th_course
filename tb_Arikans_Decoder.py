import numpy as np
import Arikans_Coder as sut1
import Arikans_Decoder as sut2
import BSC_channel as channel
import NR_reliability_sequence as reliableBits


def print_diff(a, b, label):
    diff = (a != b)
    n_err = np.count_nonzero(diff)
    print(f"  [{label}] расхождений: {n_err}")
    if n_err > 0:
        idx = np.flatnonzero(diff)
        print(f"  [{label}] индексы расхождений: {idx}")
    return n_err


if __name__ == "__main__":
    #np.random.seed(0)

    n = 5
    N = 2 ** n
    K = 15
    A = reliableBits.get_info_positions(N, K)

    data = sut1.generate_data(K)
    code_blocks, G, data_for_decoder, data = sut1.coder(n, A, data)
    x = data_for_decoder

    print("Информационные биты:", data)
    inform_bit_positions = np.zeros(N, dtype=int)
    for i in range (N):
        if i in A:
            inform_bit_positions[i] = 1
    print(inform_bit_positions, "Позиции, куда вставляются информационные биты (1), замороженные (0)")
    print(code_blocks,"Информационные биты + замороженные биты:")
    print("Закодированное слово x:", x)

    print("Тест 1: БЕЗ шума")

    u_hat, c_hat = sut2.SC_decoder(A, n, x, 0.0)

    print("u     :", code_blocks)
    print("u_hat :", u_hat)
    err_u = print_diff(code_blocks, u_hat, "вектор u")

    print("x     :", x)
    print("c_hat :", c_hat)
    err_c = print_diff(x, c_hat, "кодовое слово")

    verdict1 = "PASS" if (err_u == 0 and err_c == 0) else "FAIL"
    print("Результат теста 1:", verdict1)

    p = 0.2

    print("Тест 2: BSC канал, вероятость ошибки p = ", p)

    y = channel.BSC_channel(x, p)

    u_hat, c_hat = sut2.SC_decoder(A, n, y, p)

    print("y     :", y)               # вход декодера (зашумленные данные)
    print("x     :", x)               # что было послано (данные с выхода кодера, без шума)
    print("c_hat :", c_hat)           # что восстановил декодер (выход декодера)
    err_c = print_diff(x, c_hat, "кодовое слово")

    print("u     :", code_blocks)
    print("u_hat :", u_hat)
    err_u = print_diff(code_blocks, u_hat, "вектор u")

    err_info = np.count_nonzero(u_hat[A] != data)
    print("Количество ошибок в информационных битах:", err_info)

    verdict2 = "PASS" if err_info == 0 else "FAIL"
    print("Результат теста 2 (по информационным битам):", verdict2)