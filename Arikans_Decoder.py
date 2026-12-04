import numpy as np

def init_P0(y, p):
    N = len(y)
    P0 = np.zeros((N, 2), dtype=float)

    P0[:, 0] = np.where(y == 0, 1 - p, p)
    P0[:, 1] = np.where(y == 0, p, 1 - p)

    return P0

def recursivelyCalcP(P,B,n,layer,phase) :
    if (layer == 0) :
        return
    else :
        psi = phase // 2
    if (phase % 2 == 0) :
        recursivelyCalcP(P,B,n,layer-1,psi)
    for beta in range(2 ** (n-layer)):
        #beta - is number of node into layer, phase - is current bit into node
        i_current = phase + (2 ** layer) * beta
        i_left = psi + (2**(layer-1)) * (2 * beta)
        i_right = psi + (2**(layer-1)) * (2 * beta + 1)

        #explanation of the operating principle in Figure 1
        if (phase % 2 == 0):
            for u_prime in range(2):
                total = 0.0
                for u_double in range(2):
                    total += (0.5 * P[layer-1][i_left][u_prime ^ u_double] * P[layer-1][i_right][u_double])
                P[layer][i_current][u_prime] = total
        else :
            i_previous = (phase - 1) + (2 ** layer) * beta
            u_prime = B[layer][i_previous]
            for u_double in range(2):
                P[layer][i_current][u_double] = (0.5 * P[layer-1][i_left][u_prime ^ u_double] * P[layer-1][i_right][u_double])

def recursivelyUpdateB(B,n,layer,phase) :
    psi = phase // 2

    for beta in range(2**(n-layer)):
        i_current = phase + (2 ** layer) * beta
        i_previous = (phase - 1) + (2 ** layer) * beta
        i_left = psi + (2 ** (layer - 1)) * (2 * beta)
        i_right = psi + (2 ** (layer - 1)) * (2 * beta + 1)

        B[layer-1][i_left] = B[layer][i_previous] ^ B[layer][i_current]
        B[layer-1][i_right] = B[layer][i_current]
    if (psi % 2 == 1) :
        recursivelyUpdateB(B,n,layer-1,psi)

def SC_decoder(A,n,input_data,p) :
    N = 2 ** n
    P = [np.zeros((N, 2), dtype=float) for i in range(n + 1)]
    B = [np.zeros(N, dtype=int) for i in range(n + 1)]

    P[0][:] = init_P0(input_data, p)

    for phase in range(N):
        recursivelyCalcP(P,B,n,n,phase)
        if (phase not in A):
            B[n][phase] = 0
        else:
            if (P[n][phase][0] > P[n][phase][1]):
                B[n][phase] = 0
            else:
                B[n][phase] = 1
        if  (phase % 2 == 1):
            recursivelyUpdateB(B,n,n,phase)
    return B[n].copy(), B[0].copy()