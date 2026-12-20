# tb_Tal_Vardy.py
import numpy as np
import Arikans_Coder as encoder
import Tal_Vardy_Decoder as scl_decoder
import BSC_channel as channel
import NR_reliability_sequence as reliability


def print_diff(expected, actual, label):
    n_err = np.count_nonzero(expected != actual)
    print(f"  [{label}] расхождений: {n_err}")
    if n_err > 0:
        print(f"  [{label}] позиции расхождений: {np.flatnonzero(expected != actual)}")
    return n_err


def bits_from_codeword(codeword, n):
    N = 2 ** n
    F = np.array([[1, 0], [1, 1]])
    F_n = F.copy()
    for _ in range(n - 1):
        F_n = np.kron(F_n, F)
    bitrev = np.array([int(format(i, f'0{n}b')[::-1], 2) for i in range(N)])
    return ((np.asarray(codeword) @ F_n) % 2)[bitrev]


if __name__ == "__main__":

    n = 10
    N = 2 ** n
    K = 200
    L = 8
    info_positions = reliability.get_info_positions(N, K)

    message = encoder.generate_data(K)
    bits_before_encoding, G, sent_codeword, message = \
        encoder.coder(n, info_positions, message)

    print("N =", N, " K =", K, " L =", L)
    print("Информационные позиции:", info_positions)

    print("\nТест 1: БЕЗ шума")

    recovered_codeword = scl_decoder.SCL_decoder(info_positions, sent_codeword, n, 0.0, L)
    bits_after_decoding = bits_from_codeword(recovered_codeword, n)

    err_u = print_diff(bits_before_encoding, bits_after_decoding, "вектор u")
    err_c = print_diff(sent_codeword, recovered_codeword, "кодовое слово")

    verdict1 = "PASS" if (err_u == 0 and err_c == 0) else "FAIL"
    print("Результат теста 1:", verdict1)

    p = 0.2

    print("\nТест 2: BSC канал, вероятность ошибки p =", p)

    received_noisy = channel.BSC_channel(sent_codeword, p)

    recovered_codeword = scl_decoder.SCL_decoder(info_positions, received_noisy, n, p, L)
    bits_after_decoding = bits_from_codeword(recovered_codeword, n)

    print("Ошибок канала:", np.count_nonzero(received_noisy != sent_codeword))
    err_c = print_diff(sent_codeword, recovered_codeword, "кодовое слово")
    err_u = print_diff(bits_before_encoding, bits_after_decoding, "вектор u")

    err_info = np.count_nonzero(bits_after_decoding[info_positions] != message)
    print("Количество ошибок в информационных битах:", err_info)

    verdict2 = "PASS" if err_info == 0 else "FAIL"
    print("Результат теста 2 (по информационным битам):", verdict2)