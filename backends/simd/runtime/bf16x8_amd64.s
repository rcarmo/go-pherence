#include "textflag.h"

// Eight BF16 rows share each F32 activation load. Each accumulator retains
// the x4 kernel's eight-lane FMA sequence and identical horizontal reduction.
// No changed precision or reordered products within an output row.
TEXT ·bf16DotF32x8Asm(SB), NOSPLIT, $0-80
    MOVQ out_base+0(FP), R14
    MOVQ w_base+24(FP), SI
    MOVQ x_base+48(FP), DI
    MOVQ cols+72(FP), CX
    MOVQ CX, R8
    SHLQ $1, R8
    LEAQ (SI)(R8*1), BX
    LEAQ (BX)(R8*1), DX
    LEAQ (DX)(R8*1), R9
    LEAQ (R9)(R8*1), R10
    LEAQ (R10)(R8*1), R11
    LEAQ (R11)(R8*1), R12
    LEAQ (R12)(R8*1), R13
    VXORPS Y0, Y0, Y0
    VXORPS Y1, Y1, Y1
    VXORPS Y2, Y2, Y2
    VXORPS Y3, Y3, Y3
    VXORPS Y4, Y4, Y4
    VXORPS Y5, Y5, Y5
    VXORPS Y6, Y6, Y6
    VXORPS Y7, Y7, Y7
    CMPQ CX, $8
    JL reduce
loop8:
    VMOVUPS (DI), Y8
    VPMOVZXWD (SI), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y0
    VPMOVZXWD (BX), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y1
    VPMOVZXWD (DX), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y2
    VPMOVZXWD (R9), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y3
    VPMOVZXWD (R10), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y4
    VPMOVZXWD (R11), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y5
    VPMOVZXWD (R12), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y6
    VPMOVZXWD (R13), Y9
    VPSLLD $16, Y9, Y9
    VFMADD231PS Y8, Y9, Y7
    ADDQ $16, SI
    ADDQ $16, BX
    ADDQ $16, DX
    ADDQ $16, R9
    ADDQ $16, R10
    ADDQ $16, R11
    ADDQ $16, R12
    ADDQ $16, R13
    ADDQ $32, DI
    SUBQ $8, CX
    CMPQ CX, $8
    JGE loop8
reduce:
    VEXTRACTF128 $1, Y0, X9
    VADDPS X9, X0, X0
    VHADDPS X0, X0, X0
    VHADDPS X0, X0, X0
    VEXTRACTF128 $1, Y1, X9
    VADDPS X9, X1, X1
    VHADDPS X1, X1, X1
    VHADDPS X1, X1, X1
    VEXTRACTF128 $1, Y2, X9
    VADDPS X9, X2, X2
    VHADDPS X2, X2, X2
    VHADDPS X2, X2, X2
    VEXTRACTF128 $1, Y3, X9
    VADDPS X9, X3, X3
    VHADDPS X3, X3, X3
    VHADDPS X3, X3, X3
    VEXTRACTF128 $1, Y4, X9
    VADDPS X9, X4, X4
    VHADDPS X4, X4, X4
    VHADDPS X4, X4, X4
    VEXTRACTF128 $1, Y5, X9
    VADDPS X9, X5, X5
    VHADDPS X5, X5, X5
    VHADDPS X5, X5, X5
    VEXTRACTF128 $1, Y6, X9
    VADDPS X9, X6, X6
    VHADDPS X6, X6, X6
    VHADDPS X6, X6, X6
    VEXTRACTF128 $1, Y7, X9
    VADDPS X9, X7, X7
    VHADDPS X7, X7, X7
    VHADDPS X7, X7, X7
    TESTQ CX, CX
    JZ done
scalar:
    VMOVSS (DI), X8
    MOVWLZX (SI), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X0
    MOVWLZX (BX), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X1
    MOVWLZX (DX), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X2
    MOVWLZX (R9), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X3
    MOVWLZX (R10), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X4
    MOVWLZX (R11), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X5
    MOVWLZX (R12), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X6
    MOVWLZX (R13), AX
    SHLL $16, AX
    MOVL AX, X9
    VFMADD231SS X8, X9, X7
    ADDQ $2, SI
    ADDQ $2, BX
    ADDQ $2, DX
    ADDQ $2, R9
    ADDQ $2, R10
    ADDQ $2, R11
    ADDQ $2, R12
    ADDQ $2, R13
    ADDQ $4, DI
    DECQ CX
    JNZ scalar
done:
    VMOVSS X0, 0(R14)
    VMOVSS X1, 4(R14)
    VMOVSS X2, 8(R14)
    VMOVSS X3, 12(R14)
    VMOVSS X4, 16(R14)
    VMOVSS X5, 20(R14)
    VMOVSS X6, 24(R14)
    VMOVSS X7, 28(R14)
    VZEROUPPER
    RET
