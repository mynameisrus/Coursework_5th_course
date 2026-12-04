import numpy as np

def initializeDataStructures(m, L) :
    D = {}
    D['m'] = m
    D['L'] = L
    D['inactivePathIndices'] = []
    D['activePath'] = np.zeros(L, dtype=bool)
    D['arrayPointer_P'] = [[None] * L for _ in range(m + 1)]
    D['arrayPointer_C'] = [[None] * L for _ in range(m + 1)]
    D['pathIndexToArrayIndex'] = [[0] * L for _ in range(m + 1)]
    D['inactiveArrayIndices'] = [[] for _ in range(m + 1)]
    D['arrayReferenceCount'] = [[0] * L for _ in range(m + 1)]

    for layer in range(m + 1):
        for s in range(L):
            D['arrayPointer_P'][layer][s] = np.zeros((2**(m - layer), 2), dtype=float)
            D['arrayPointer_C'][layer][s] = np.zeros((2**(m - layer), 2), dtype=int)
            D['arrayReferenceCount'][layer][s] = 0
            D['inactiveArrayIndices'][layer].append(s)

    for l in range(L):
        D['activePath'][l] = False
        D['inactivePathIndices'].append(l)

    return D

def assignInitialPath(D):
    l = D['inactivePathIndices'].pop()
    D['activePath'][l] = True
    for layer in range(D['m'] + 1):
        s = D['inactiveArrayIndices'][layer].pop()
        D['pathIndexToArrayIndex'][layer][l] = s
        D['arrayReferenceCount'][layer][s] = 1
    return l

def clonePath(D, l):
    l_prime = D['inactivePathIndices'].pop()
    D['activePath'][l_prime] = True
    for layer in range(D['m'] + 1):
        s = D['pathIndexToArrayIndex'][layer][l]
        D['pathIndexToArrayIndex'][layer][l_prime] = s
        D['arrayReferenceCount'][layer][s] += 1
    return l_prime

def killPath(D, l):
    D['activePath'][l] = False
    D['inactivePathIndices'].append(l)
    for layer in range(D['m'] + 1):
        s = D['pathIndexToArrayIndex'][layer][l]
        D['arrayReferenceCount'][layer][s] -= 1
        if (D['arrayReferenceCount'][layer][s] == 0):
            D['inactiveArrayIndices'][layer].append(s)

def getArrayPointer_P(D, layer, l):
    s = D['pathIndexToArrayIndex'][layer][l]
    if (D['arrayReferenceCount'][layer][s] == 1):
        s_prime = s
    else:
        s_prime = D['inactiveArrayIndices'][layer].pop()
        D['arrayPointer_P'][layer][s_prime] = D['arrayPointer_P'][layer][s].copy()
        D['arrayPointer_C'][layer][s_prime] = D['arrayPointer_C'][layer][s].copy()
        D['arrayReferenceCount'][layer][s] -= 1
        D['arrayReferenceCount'][layer][s_prime] = 1
        D['pathIndexToArrayIndex'][layer][l] = s_prime

    return D['arrayPointer_P'][layer][s_prime]

def getArrayPointer_C(D, layer, l):
    s = D['pathIndexToArrayIndex'][layer][l]
    if (D['arrayReferenceCount'][layer][s] == 1):
        s_prime = s
    else:
        s_prime = D['inactiveArrayIndices'][layer].pop()
        D['arrayPointer_C'][layer][s_prime] = D['arrayPointer_C'][layer][s].copy()
        D['arrayPointer_P'][layer][s_prime] = D['arrayPointer_P'][layer][s].copy()
        D['arrayReferenceCount'][layer][s] -= 1
        D['arrayReferenceCount'][layer][s_prime] = 1
        D['pathIndexToArrayIndex'][layer][l] = s_prime

    return D['arrayPointer_C'][layer][s_prime]

def recursivelyCalcP(D, layer, phase):
    if layer == 0:
        return
    psi = phase // 2
    if (phase % 2 == 0):
        recursivelyCalcP(D, layer-1, psi)
    sigma = 0.0
    for l in range(D['L']):
        if (D['activePath'][l] == False):
            continue
        P_lam = getArrayPointer_P(D, layer, l)
        P_prev = getArrayPointer_P(D, layer-1, l)
        C_lam = getArrayPointer_C(D, layer, l)
        for beta in range(2**(D['m']-layer)):
            if (phase % 2 == 0):
                for u_prime in range(2):
                    total = 0.0
                    for u_double in range(2):
                        total += (0.5 * P_prev[2*beta][u_prime ^ u_double] * P_prev[2*beta+1][u_double])
                    P_lam[beta][u_prime] = total
                    sigma = max(sigma, total)
            else:
                u_prime = int(C_lam[beta][0])
                for u_double in range(2):
                    val = (0.5 * P_prev[2*beta][u_prime ^ u_double] * P_prev[2*beta+1][u_double])
                    P_lam[beta][u_double] = val
                    sigma = max(sigma, val)

    if sigma == 0.0:
        sigma = 1.0

    for l in range(D['L']):
        if (D['activePath'][l] == False):
            continue
        P_lam = getArrayPointer_P(D, layer, l)
        for beta in range(2**(D['m']-layer)):
            for u in range(2):
                P_lam[beta][u] = P_lam[beta][u] / sigma

def recursivelyUpdateC(D, layer, phase):
    psi = phase // 2
    for l in range(D['L']):
        if (D['activePath'][l] == False):
            continue
        C_lam = getArrayPointer_C(D, layer, l)
        C_prev = getArrayPointer_C(D, layer-1, l)
        for beta in range(2**(D['m']-layer)):
            C_prev[2*beta][psi % 2] = C_lam[beta][0] ^ C_lam[beta][1]
            C_prev[2*beta+1][psi % 2] = C_lam[beta][1]
    if (psi % 2 == 1):
        recursivelyUpdateC(D, layer-1, psi)

def SCL_decoder(A, y, m, p, L):
    N = 2**m
    D = initializeDataStructures(m, L)
    l = assignInitialPath(D)
    P_0 = getArrayPointer_P(D, 0, l)
    for beta in range(N):
        P_0[beta][0] = (1 - p) if y[beta] == 0 else p
        P_0[beta][1] = p if y[beta] == 0 else (1 - p)
    for phase in range(N):
        recursivelyCalcP(D, m, phase)
        if phase not in A:
            for l in range(L):
                if not D['activePath'][l]:
                     continue
                C_m = getArrayPointer_C(D, m, l)
                C_m[0][phase % 2] = 0
        else:
            continuePaths_UnfrozenBit(D, phase)
        if (phase % 2 == 1):
            recursivelyUpdateC(D, m, phase)

    l_prime = 0
    p_prime = 0
    for l in range(L):
        if D['activePath'][l] == False:
            continue
        C_m = getArrayPointer_C(D, m, l)
        P_m = getArrayPointer_P(D, m, l)
        if p_prime < P_m[0][C_m[0][1]]:
            l_prime = l
            p_prime = P_m[0][C_m[0][1]]

    C_0 = getArrayPointer_C(D, 0, l_prime)
    return np.array([C_0[b][0] for b in range(N)], dtype=int)

def continuePaths_UnfrozenBit(D, phase):
    L, m = D['L'], D['m']
    probForks = np.full((L, 2), -1.0)
    i = 0
    for l in range(L):
        if (D['activePath'][l]) == True:
            P_m = getArrayPointer_P(D, m, l)
            probForks[l][0] = P_m[0][0]
            probForks[l][1] = P_m[0][1]
            i += 1
        else:
            probForks[l][0] = -1
            probForks[l][1] = -1
    rho = min(2*i, L)
    contForks = np.zeros((L, 2), dtype=bool)

    flat = probForks.flatten()
    order = sorted(range(2*L), key=lambda t: (-flat[t], -(t % 2)))
    for t in order[:rho]:
        if flat[t] >= 0.0:
            contForks[t // 2][t % 2] = True

    for l in range(L):
        if (D['activePath'][l]) == False:
            continue
        if ((contForks[l][0] == False) and (contForks[l][1] == False)):
            killPath(D, l)

    for l in range(L):
        if ((contForks[l][0] == False) and (contForks[l][1] == False)):
            continue
        C_m = getArrayPointer_C(D, m, l)
        if ((contForks[l][0] == True) and (contForks[l][1] == True)):
            C_m[0][phase % 2] = 0
            l_prime = clonePath(D, l)
            C_m = getArrayPointer_C(D, m, l_prime)
            C_m[0][phase % 2] = 1
        else:
            if (contForks[l][0] == True):
                C_m[0][phase % 2] = 0
            else:
                C_m[0][phase % 2] = 1