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
