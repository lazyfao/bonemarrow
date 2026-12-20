/* SPDX-License-Identifier: Apache-2.0
 * Same serial and parallel kernels, bitwise comparison on uneven ranges.
 * Also exercised by OVMF, with the actual firmware vector adapter. */
#include "efi_workers.h"
#include "gguf_math.h"
#include "dense_math.h"
#include "bulk_memory.h"

enum { ROWS=521 };
static float inputs[256],expected[ROWS],other[ROWS],actual[ROWS],up[ROWS],scratch[256];
static uint8_t packed[ROWS*272];
static struct mw_gguf_matrix matrix;
static int MW_ABI serial(void *group){
    if(mw_gguf_matvec(&matrix,inputs,expected,scratch,256))return 1;
    return group&&(mw_gguf_matvec(&matrix,inputs,other,scratch,256)||mw_silu_mul(expected,other,matrix.rows));
}
static int numeric_case(unsigned type,U stride,int group){
    matrix=(struct mw_gguf_matrix){type,256,group?512:ROWS,0,packed};
    matrix.bytes=matrix.rows*stride;
    for(unsigned i=0;i<256;i++){uint32_t bits=0x3d800000u+i*71;mw_bulk_copy(inputs+i,&bits,4);}
    for(U i=0;i<matrix.bytes;i++)packed[i]=(uint8_t)((i*13+i/11)%48+1);
    if(mw_scoped(serial,group?&matrix:NULL))return 1;
    mw_bulk_fill(actual,255,sizeof actual);
    mw_bulk_fill(up,255,sizeof up);
    if(group?mw_workers_group(NULL,&matrix,&matrix,inputs,actual,up,scratch):
             mw_workers_rows(NULL,&matrix,inputs,actual,scratch))return 2;
    for(U i=0;i<matrix.rows*sizeof(float);i++){
        if(((uint8_t*)actual)[i]!=((uint8_t*)expected)[i])return 3;
        if(group&&((uint8_t*)up)[i]!=((uint8_t*)other)[i])return 4;
    }
    return 0;
}
