#include "textflag.h"

// func axpySSE(dst, x *float32, a float32, n int)
TEXT ·axpySSE(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVSS a+16(FP), X0
	SHUFPS $0, X0, X0
	MOVQ n+24(FP), CX
	SHLQ $2, CX
	XORQ AX, AX
	CMPQ AX, CX
	JGE done
loop:
	MOVUPS (SI)(AX*1), X1
	MULPS X0, X1
	MOVUPS (DI)(AX*1), X2
	ADDPS X1, X2
	MOVUPS X2, (DI)(AX*1)
	ADDQ $16, AX
	CMPQ AX, CX
	JLT loop
done:
	RET

// func gemvSSE(dst, w, x *float32, rows, n, stride int)
TEXT ·gemvSSE(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ w+8(FP), SI
	MOVQ x+16(FP), DX
	MOVQ rows+24(FP), R8
	MOVQ n+32(FP), R9
	MOVQ stride+40(FP), R10
	SHLQ $2, R10
	XORQ AX, AX

chunk16:
	LEAQ   16(AX), BX
	CMPQ   BX, R9
	JGT    chunk4
	MOVUPS 0(DI)(AX*4), X0
	MOVUPS 16(DI)(AX*4), X1
	MOVUPS 32(DI)(AX*4), X2
	MOVUPS 48(DI)(AX*4), X3
	LEAQ   (SI)(AX*4), R11
	XORQ   CX, CX

row16:
	CMPQ   CX, R8
	JGE    store16
	MOVSS  (DX)(CX*4), X8
	SHUFPS $0, X8, X8
	MOVUPS 0(R11), X9
	MULPS  X8, X9
	ADDPS  X9, X0
	MOVUPS 16(R11), X10
	MULPS  X8, X10
	ADDPS  X10, X1
	MOVUPS 32(R11), X11
	MULPS  X8, X11
	ADDPS  X11, X2
	MOVUPS 48(R11), X12
	MULPS  X8, X12
	ADDPS  X12, X3
	ADDQ   R10, R11
	INCQ   CX
	JMP    row16

store16:
	MOVUPS X0, 0(DI)(AX*4)
	MOVUPS X1, 16(DI)(AX*4)
	MOVUPS X2, 32(DI)(AX*4)
	MOVUPS X3, 48(DI)(AX*4)
	MOVQ   BX, AX
	JMP    chunk16

chunk4:
	LEAQ   4(AX), BX
	CMPQ   BX, R9
	JGT    gemvdone
	MOVUPS (DI)(AX*4), X0
	LEAQ   (SI)(AX*4), R11
	XORQ   CX, CX

row4:
	CMPQ   CX, R8
	JGE    store4
	MOVSS  (DX)(CX*4), X8
	SHUFPS $0, X8, X8
	MOVUPS (R11), X9
	MULPS  X8, X9
	ADDPS  X9, X0
	ADDQ   R10, R11
	INCQ   CX
	JMP    row4

store4:
	MOVUPS X0, (DI)(AX*4)
	MOVQ   BX, AX
	JMP    chunk4

gemvdone:
	RET
