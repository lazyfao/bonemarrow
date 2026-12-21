/* SPDX-License-Identifier: Apache-2.0 */
#include "efi_source.h"
static uint8_t slot[5u<<20] __attribute__((aligned(4096)));
U MW_EFI fixture(void *image,System *st){
    (void)image;
    Services *bs=st->boot;
    U addr=UINT32_MAX;
    if(bs->pages(1,2,MW_SOURCE_WINDOW/4096,&addr))return MW_EFI_ERROR(9);
    MwSource s;
    int bad=mw_source_bind(&s,bs,(void*)addr,20u<<20,5)||mw_source_choose(&s,1216,slot,sizeof slot);
    for(unsigned m=0;m<MW_MODES&&!bad;m++)if(s.ticks[m]){
        s.mode=m;
        U n=2162688,off=(20u<<20)-n-320;
        slot[4095]=0xaa;slot[4096+n]=0xbb;
        bad=mw_source_read(&s,off,slot+4096,n)||slot[4095]!=0xaa||slot[4096+n]!=0xbb;
        for(U j=0;j<n&&!bad;j++)bad=slot[j+4096]!=(uint8_t)(j+off);
    }
    if(mw_source_close(&s)||bs->free_pages(addr,MW_SOURCE_WINDOW/4096))bad=1;
    if(s.ticks[MW_QUEUE]&&!bad)st->out->text(st->out,L"Q2 OK\r\n");
    st->out->text(st->out,bad?L"UEFI reader failed\r\n":L"UEFI reader OK\r\n");
    return bad?MW_EFI_ERROR(7):0;
}
