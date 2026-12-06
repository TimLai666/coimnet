#include "textflag.h"

// func stepSigmoidSSE(drive, v, y, bias, gain, gb, alpha *float32, k *[29][4]uint32, n, softsign int) (nonfinite int)
// Each line mirrors one float32 operation of stepSigmoid, in its order.
// BX collects, as a MOVMSKPS mask, the lanes whose new voltage is NaN or
// infinite (nv-nv unordered).
TEXT ·stepSigmoidSSE(SB), NOSPLIT, $0-88
	MOVQ drive+0(FP), DI
	MOVQ v+8(FP), R8
	MOVQ y+16(FP), R9
	MOVQ bias+24(FP), R10
	MOVQ gain+32(FP), R11
	MOVQ gb+40(FP), R12
	MOVQ alpha+48(FP), R13
	MOVQ k+56(FP), CX
	MOVQ n+64(FP), DX
	MOVQ softsign+72(FP), R14
	SHLQ $2, DX
	XORQ SI, SI
	XORQ BX, BX
	CMPQ SI, DX
	JGE done
loop:
	// d = drive + bias
	MOVUPS (DI)(SI*1), X0
	MOVUPS (R10)(SI*1), X1
	ADDPS X1, X0
	// z = gain*d + gb
	MOVUPS (R11)(SI*1), X1
	MULPS X0, X1
	MOVUPS (R12)(SI*1), X2
	ADDPS X2, X1
	// mask = all ones where z < 0
	MOVAPS X1, X2
	PSRAL $31, X2
	// x = max(-|z|, -87)
	MOVAPS X1, X3
	MOVUPS 0(CX), X15
	ANDPS X15, X3
	MOVUPS 16(CX), X15
	XORPS X15, X3
	MOVUPS 32(CX), X15
	MAXPS X15, X3
	// n = float32(int32(x*log2e - .5))
	MOVAPS X3, X4
	MOVUPS 48(CX), X15
	MULPS X15, X4
	MOVUPS 64(CX), X15
	SUBPS X15, X4
	CVTTPS2PL X4, X5
	CVTPL2PS X5, X6
	// r = x - n*c1 - n*c2
	MOVAPS X6, X7
	MOVUPS 80(CX), X15
	MULPS X15, X7
	MOVAPS X3, X8
	SUBPS X7, X8
	MOVAPS X6, X7
	MOVUPS 96(CX), X15
	MULPS X15, X7
	SUBPS X7, X8
	// p = ((((p0*r+p1)*r+p2)*r+p3)*r+p4)*r + p5
	MOVUPS 112(CX), X9
	MULPS X8, X9
	MOVUPS 128(CX), X15
	ADDPS X15, X9
	MULPS X8, X9
	MOVUPS 144(CX), X15
	ADDPS X15, X9
	MULPS X8, X9
	MOVUPS 160(CX), X15
	ADDPS X15, X9
	MULPS X8, X9
	MOVUPS 176(CX), X15
	ADDPS X15, X9
	MULPS X8, X9
	MOVUPS 192(CX), X15
	ADDPS X15, X9
	// p = p*r*r + r + 1
	MULPS X8, X9
	MULPS X8, X9
	ADDPS X8, X9
	MOVUPS 208(CX), X15
	ADDPS X15, X9
	// e = p * 2^n
	MOVUPS 240(CX), X15
	PADDL X15, X5
	PSLLL $23, X5
	MULPS X5, X9
	// s = 1/(1+e); se = e*s; s = z < 0 ? se : s
	MOVUPS 208(CX), X10
	ADDPS X9, X10
	MOVUPS 208(CX), X11
	DIVPS X10, X11
	MOVAPS X9, X12
	MULPS X11, X12
	MOVAPS X2, X13
	ANDNPS X11, X13
	ANDPS X2, X12
	ORPS X12, X13
	// a = min(2*alpha*s, 1)
	MOVUPS (R13)(SI*1), X14
	MOVUPS 224(CX), X15
	MULPS X15, X14
	MULPS X13, X14
	MOVUPS 208(CX), X15
	MINPS X15, X14
	// nv = v + a*(d - v)
	MOVUPS (R8)(SI*1), X1
	MOVAPS X0, X2
	SUBPS X1, X2
	MULPS X14, X2
	ADDPS X2, X1
	MOVUPS X1, (R8)(SI*1)
	// BX |= lanes where nv-nv is unordered (nv not finite)
	MOVAPS X1, X3
	SUBPS X1, X3
	CMPPS X3, X3, 3
	MOVMSKPS X3, AX
	ORQ AX, BX
	TESTQ R14, R14
	JNZ softsign
	// tanh: x = max(min(nv, clamp), -clamp)
	MOVAPS X1, X3
	MOVUPS 256(CX), X15
	MINPS X15, X3
	MOVUPS 272(CX), X15
	MAXPS X15, X3
	MOVAPS X3, X4
	MULPS X3, X4
	MOVAPS X4, X5
	MULPS X4, X5
	// t1 = a1 + a3*y
	MOVUPS 304(CX), X6
	MULPS X4, X6
	MOVUPS 288(CX), X15
	ADDPS X15, X6
	// t2 = y2*(a5 + a7*y)
	MOVUPS 336(CX), X7
	MULPS X4, X7
	MOVUPS 320(CX), X15
	ADDPS X15, X7
	MULPS X5, X7
	// t3 = (y2*y2)*((a9 + a11*y) + y2*a13)
	MOVUPS 368(CX), X8
	MULPS X4, X8
	MOVUPS 352(CX), X15
	ADDPS X15, X8
	MOVUPS 384(CX), X9
	MULPS X5, X9
	ADDPS X9, X8
	MOVAPS X5, X9
	MULPS X5, X9
	MULPS X9, X8
	// p = x*((t1 + t2) + t3)
	ADDPS X7, X6
	ADDPS X8, X6
	MULPS X3, X6
	// q = (b0 + b2*y) + y2*(b4 + b6*y)
	MOVUPS 416(CX), X7
	MULPS X4, X7
	MOVUPS 400(CX), X15
	ADDPS X15, X7
	MOVUPS 448(CX), X8
	MULPS X4, X8
	MOVUPS 432(CX), X15
	ADDPS X15, X8
	MULPS X5, X8
	ADDPS X8, X7
	DIVPS X7, X6
	MOVUPS X6, (R9)(SI*1)
next:
	ADDQ $16, SI
	CMPQ SI, DX
	JLT loop
done:
	MOVQ BX, ret+80(FP)
	RET
softsign:
	// y = nv / (1 + |nv|)
	MOVAPS X1, X3
	MOVUPS 0(CX), X15
	ANDPS X15, X3
	MOVUPS 208(CX), X15
	ADDPS X15, X3
	MOVAPS X1, X6
	DIVPS X3, X6
	MOVUPS X6, (R9)(SI*1)
	JMP next

// func blockDotSSE(w *float32, src *int32, row *float32, blocks int) float32
// X0 holds lanes 0-3 and X1 lanes 4-7 of blockDotGo's accumulators; the end
// adds them as ((a0+a4)+(a1+a5))+((a2+a6)+(a3+a7)).
TEXT ·blockDotSSE(SB), NOSPLIT, $0-36
	MOVQ w+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ row+16(FP), R8
	MOVQ blocks+24(FP), CX
	XORPS X0, X0
	XORPS X1, X1
	TESTQ CX, CX
	JLE sum
block:
	MOVLQSX (SI), AX
	MOVUPS (R8)(AX*4), X2
	MOVUPS 16(R8)(AX*4), X3
	MOVUPS (DI), X4
	MOVUPS 16(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	ADDQ $32, DI
	ADDQ $4, SI
	DECQ CX
	JNZ block
sum:
	// X0 = (a0+a4, a1+a5, a2+a6, a3+a7)
	ADDPS X1, X0
	MOVAPS X0, X1
	SHUFPS $0xB1, X1, X1
	// X1 = (a1+a5, a0+a4, a3+a7, a2+a6); X0+X1 lane 0 = (a0+a4)+(a1+a5), lane 2 = (a2+a6)+(a3+a7)
	ADDPS X1, X0
	MOVHLPS X0, X1
	ADDSS X1, X0
	MOVSS X0, ret+32(FP)
	RET

// func tileDotSSE(w *float32, src *int32, row *float32, tiles int, out *[8]float32)
// For each tile and each of its eight sources j in order, broadcast row[src+j]
// and add it times the weights of nodes 0-3 (X0) and 4-7 (X1), as tileDotGo.
TEXT ·tileDotSSE(SB), NOSPLIT, $0-40
	MOVQ w+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ row+16(FP), R8
	MOVQ tiles+24(FP), CX
	MOVQ out+32(FP), R9
	XORPS X0, X0
	XORPS X1, X1
	TESTQ CX, CX
	JLE tdone
tile:
	MOVLQSX (SI), AX
	LEAQ (R8)(AX*4), R10
	// source j=0: X2 = row[src+0] in every lane
	MOVSS 0(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 0(DI), X4
	MOVUPS 16(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=1: X2 = row[src+1] in every lane
	MOVSS 4(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 32(DI), X4
	MOVUPS 48(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=2: X2 = row[src+2] in every lane
	MOVSS 8(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 64(DI), X4
	MOVUPS 80(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=3: X2 = row[src+3] in every lane
	MOVSS 12(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 96(DI), X4
	MOVUPS 112(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=4: X2 = row[src+4] in every lane
	MOVSS 16(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 128(DI), X4
	MOVUPS 144(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=5: X2 = row[src+5] in every lane
	MOVSS 20(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 160(DI), X4
	MOVUPS 176(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=6: X2 = row[src+6] in every lane
	MOVSS 24(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 192(DI), X4
	MOVUPS 208(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	// source j=7: X2 = row[src+7] in every lane
	MOVSS 28(R10), X2
	SHUFPS $0, X2, X2
	MOVAPS X2, X3
	MOVUPS 224(DI), X4
	MOVUPS 240(DI), X5
	MULPS X4, X2
	MULPS X5, X3
	ADDPS X2, X0
	ADDPS X3, X1
	ADDQ $256, DI
	ADDQ $4, SI
	DECQ CX
	JNZ tile
tdone:
	MOVUPS X0, (R9)
	MOVUPS X1, 16(R9)
	RET

// func diagAddSSE(drive, in, w, row, tsum *float32, n int)
TEXT ·diagAddSSE(SB), NOSPLIT, $0-48
	MOVQ drive+0(FP), DI
	MOVQ in+8(FP), SI
	MOVQ w+16(FP), R8
	MOVQ row+24(FP), R9
	MOVQ tsum+32(FP), R10
	MOVQ n+40(FP), CX
	XORQ AX, AX

diag4:
	LEAQ 4(AX), DX
	CMPQ DX, CX
	JGT  diag1
	MOVUPS (R8)(AX*4), X0
	MOVUPS (R9)(AX*4), X1
	MULPS  X1, X0
	MOVUPS (R10)(AX*4), X2
	ADDPS  X2, X0
	MOVUPS (SI)(AX*4), X3
	ADDPS  X0, X3
	MOVUPS X3, (DI)(AX*4)
	MOVQ   DX, AX
	JMP    diag4

diag1:
	CMPQ  AX, CX
	JGE   diagdone
	MOVSS (R8)(AX*4), X0
	MOVSS (R9)(AX*4), X1
	MULSS X1, X0
	MOVSS (R10)(AX*4), X2
	ADDSS X2, X0
	MOVSS (SI)(AX*4), X3
	ADDSS X0, X3
	MOVSS X3, (DI)(AX*4)
	INCQ  AX
	JMP   diag1

diagdone:
	RET
