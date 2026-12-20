/* SPDX-License-Identifier: Apache-2.0
 * A disposable, NONRETURNING post-ExitBootServices lifetime proof. All firmware
 * preparation and owned allocations occur before the final map/key transaction.
 * After the FIRST exit attempt, even a failure never invokes firmware cleanup
 * or returns to its caller. The supported retry is GetMemoryMap/Exit only.
 */
#include "efi_disk_reader.h"
#include "ebs_payload.h"
#include "local_chat.h"
#include "native_text.h"
typedef uint64_t U;typedef uint8_t B;
typedef U (MW_EFI *Fn)();
#define AT(p,n) (*(void**)((B*)(p)+(n)))
#define CALL(p,n,...) (((Fn)AT(p,n))(__VA_ARGS__))
#define MAP_EXTRA 16384u
#define MAP_LIMIT (1u<<20)
static void *bs;static U payload_base,payload_pages,map_base,map_pages,bootstrap_base,bootstrap_pages;
static U resident_base,resident_pages;
static U part_base[MW_STREAM_PARTS],part_pages[MW_STREAM_PARTS];
/* What a helper's private map can lend: above its 4 KiB-mapped first 2 MiB,
 * inside its identity map. Judged while firmware can still take it back. */
static int lendable(U at,U pages){
    const U limit=(U)MW_SMP_GIB<<30;
    return at>=(2u<<20)&&at<limit&&pages<=(limit-at)/4096;
}
static U features(void){
    uint32_t a,b,c,d;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(0),"c"(0));if(a<0xd)return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(1),"c"(0));
    if((c&((1u<<12)|(1u<<26)|(1u<<28)|(1u<<29)))!=((1u<<12)|(1u<<26)|(1u<<28)|(1u<<29)))return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(7),"c"(0));if(!(b&(1u<<5)))return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(0xd),"c"(0));return (a&7)==7;
}
static U before_failure(U e){
    /* This routine is reachable only before ANY ExitBootServices attempt. */
    if(bootstrap_base){U x=CALL(bs,48,bootstrap_base,bootstrap_pages);if(!e)e=x;bootstrap_base=0;}
    if(resident_pages){U x=CALL(bs,48,resident_base,resident_pages);if(!e)e=x;resident_pages=0;}
    for(unsigned i=0;i<MW_STREAM_PARTS;i++)
        if(part_pages[i]){U x=CALL(bs,48,part_base[i],part_pages[i]);if(!e)e=x;part_pages[i]=0;}
    if(map_pages){U x=CALL(bs,48,map_base,map_pages);if(!e)e=x;map_base=map_pages=0;}
    if(payload_pages){U x=CALL(bs,48,payload_base,payload_pages);if(!e)e=x;payload_base=payload_pages=0;}
    return e;
}
U MW_EFI mw_ebs_main(void *image,void *st){
    bs=AT(st,96);payload_base=payload_pages=map_base=map_pages=bootstrap_base=0;bootstrap_pages=1;
    resident_base=resident_pages=0;
    for(unsigned i=0;i<MW_STREAM_PARTS;i++)part_base[i]=part_pages[i]=0;
    if(!features())return MW_EFI_ERROR(3);
    if(mw_screen_prepare(bs))return MW_EFI_ERROR(3);
    U e=CALL(bs,256,0ULL,0ULL,0ULL,(void*)0);if(e)return e;
    const U work=mw_native_text_workspace_bytes();
    if(!work||work>(UINT64_C(1)<<40))return MW_EFI_ERROR(3);
    const U work_pages=(work+4095)/4096;
    const U need=(sizeof(MwNativeTextPayload)+4095)&~UINT64_C(4095);
    U total=need+MW_NVM_ARENA_BYTES+work_pages*4096;
    const U image_bytes=mw_native_text_image_bytes();
    if(!image_bytes||image_bytes>UINT64_MAX-4095)return MW_EFI_ERROR(3);
    const U image_pages=(image_bytes+4095)/4096;
    U at=0,pages=(total+4095)/4096;
    /* Control, stack, CR3 and the entire tiled workspace stay below 4 GiB. */
    at=UINT64_C(0xffffffff);
    if((e=CALL(bs,40,1,2,pages,&at)))return e;
    payload_base=at;payload_pages=pages;
    B *mem=(B*)at;
    const U zero_bytes=pages*4096;
    for(U i=0;i<zero_bytes;i++)mem[i]=0;
    MwNativeTextPayload *native_payload=(MwNativeTextPayload*)mem;
    MwEbsPayload *p=&native_payload->lifetime;
    native_payload->arena=mem+need;native_payload->arena_bytes=MW_NVM_ARENA_BYTES;
    native_payload->workspace=native_payload->arena+MW_NVM_ARENA_BYTES;
    native_payload->workspace_bytes=work;native_payload->workspace_pages=work_pages;
    U high=0;
    if((e=CALL(bs,40,0,2,image_pages,&high)))return before_failure(e);
    resident_base=high;resident_pages=image_pages;
    native_payload->image=(B*)(uintptr_t)high;
    /* The fixed arena above, then the cache: one allocation per part, placed
     * wherever firmware has room, below 4 GiB included. */
    if(!lendable(high,image_pages))return before_failure(MW_EFI_ERROR(3));
    for(unsigned i=0;i<MW_STREAM_PARTS;i++){
        U part=0,count=mw_native_text_part_pages(i);
        if(!count)break;
        if((e=CALL(bs,40,0,2,count,&part)))return before_failure(e);
        part_base[i]=part;part_pages[i]=count;
        if(!lendable(part,count))return before_failure(MW_EFI_ERROR(3));
        native_payload->part[i]=(B*)(uintptr_t)part;
    }
    MwSmpPayload *workers=MW_TEAM(native_payload);
    e=mw_smp_prepare(image,bs,workers);
    bootstrap_base=workers->low_page;
    if(bootstrap_base)bootstrap_pages=workers->pair.processors-1;
    if(e)return before_failure(e);
    native_payload->clock=workers->clock;
    native_payload->image_bytes=image_bytes;native_payload->image_pages=image_pages;
    U size=0,key=0,stride=0;uint32_t version=0;
    e=CALL(bs,56,&size,(void*)0,&key,&stride,&version);
    if(e!=MW_EFI_ERROR(5)||!size||size>MAP_LIMIT-MAP_EXTRA)return before_failure(e?e:MW_EFI_ERROR(24));
    U capacity=(size+MAP_EXTRA+4095)&~UINT64_C(4095);at=0;pages=capacity/4096;
    if((e=CALL(bs,40,0,2,pages,&at)))return before_failure(e);
    map_base=at;map_pages=pages;
    for(unsigned attempt=0;attempt<2;attempt++){
        size=capacity;key=stride=0;version=0;
        e=CALL(bs,56,&size,(void*)map_base,&key,&stride,&version);p->map_calls++;
        if(e||!size||size>capacity||stride<40||stride>4096||size%stride){
            if(attempt)mw_ebs_fail(e?e:MW_EFI_ERROR(24));
            return before_failure(e?e:MW_EFI_ERROR(24));
        }
        p->map_bytes=size;p->map_key=key;p->descriptor_size=stride;p->descriptor_version=version;
        U supplied=key;
        p->exit_calls++;e=CALL(bs,232,image,supplied);
        if(!e){
            mw_native_text_enter(native_payload);
        }
        if(e!=MW_EFI_ERROR(2))mw_ebs_fail(e);
    }
    mw_ebs_fail(MW_EFI_ERROR(2));
}
