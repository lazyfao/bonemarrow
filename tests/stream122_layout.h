/* SPDX-License-Identifier: Apache-2.0
 * Included by phase3_host.c only for Stream122. Synthetic physical addresses
 * below never get dereferenced. The helper tables and workspace are real. */
static int MW_ABI zeros(void *ctx,U off,void *dst,U n){
    (void)ctx;
    assert(off<=FILE_BYTES&&n<=FILE_BYTES-off&&n<=MW_TEXT_PACKED_MAX);
    memset(dst,0,n);
    return 0;
}
int __real_mw_text_step(MwText *,uint32_t,const float **,const uint32_t **);
static void layout122(MwText *t){
    const U gib=UINT64_C(1)<<30;
    assert(t->state_bytes==206635008&&t->slot[46]==35&&t->slot[47]==11);
    assert(ROUTES==384&&MW_STREAM_MAX_KEYS==12288&&MW_STREAM_PARTS==25);
    MwTextModel bad=mw_text_model;
    bad.layers++;
    assert(!mw_text_bytes(&bad,2048,MW_TEXT_PACKED_MAX));
    bad=mw_text_model;bad.file_bytes--;
    assert(!mw_text_bytes(&bad,2048,MW_TEXT_PACKED_MAX));

    /* Reserve 3 GiB low RAM, a 1 GiB MMIO hole, and 41 GiB high RAM.
     * Check all 26 allocations in each helper's real 2 MiB map. */
    sample.image_pages=mw_native_text_image_bytes()/4096;
    U total=stream_allocated(&sample);
    assert(total>MW_STREAM_WINDOW_BYTES&&total<41*gib);
    printf("Engine bytes %llu, fixed + cache %llu\n",(unsigned long long)total,MW_STREAM_WINDOW_BYTES);
    U start=45*gib-MW_STREAM_WINDOW_BYTES;
    assert(start>=4*gib);
    MwStreamConfig cfg={&mw_text_model,mw_stream_spans,MW_STREAM_SPAN_COUNT,mw_stream_fixed_sha256,
        mw_stream_expert_sha256[0],(B*)start,MW_STREAM_FIXED_BYTES,MW_STREAM_SLOT_BYTES,
        MW_STREAM_SLOTS,MW_STREAM_PART_SLOTS,{0}};
    for(unsigned k=0;k<7;k++){
        MwSmpPayload *s=&sample.workers[k];
        U base=(uintptr_t)s->tables;
        assert(!mw_smp_identity_tables(s->tables,base,0xfee00000));
        s->ap_cpu=(MwNvmeCpu){.cr0=0x80010033,.cr3=base,.cr4=0x668,.efer=0xd00,.flags=3,
                              .maxphy=36,.pat=UINT64_C(0x0007040600070406),.mtrr_default=0x806};
        s->phase=MW_IDLE;s->lane.base=gib;s->lane.bytes=sample.workspace_bytes;
        assert(!mw_smp_allow_model(s,(void*)(48*gib-4096),8192));
        assert(!mw_smp_allow_model(s,(void*)UINT64_C(0xfee00000),4096));
        assert(mw_smp_allow_model(s,cfg.window,cfg.fixed_bytes));
        U at=start+cfg.fixed_bytes;
        for(unsigned i=0;i<25;i++){
            U bytes=mw_native_text_part_pages(i)*4096;
            assert(bytes==1462763520);
            cfg.part[i]=(B*)at;
            assert(mw_smp_allow_model(s,cfg.part[i],bytes));
            at+=bytes;
        }
        assert(at==45*gib&&!mw_native_text_part_pages(25));
        assert(!mw_smp_allow_model(s,(void*)at,4096));
        assert(s->lane.part[24].at+s->lane.part[24].bytes==at);
    }
    MwNvme *c=&sample.controller;
    c->arena=(B*)(2*gib);c->initialized=c->dma_pinned=1;c->logical_bytes=FILE_BYTES;
    cfg.part[24]=cfg.part[23];
    assert(mw_stream_bind(&sample.io,c,&cfg,sample.workspace,sample.workspace_bytes)==MW_STREAM_RANGE);
    cfg.part[24]=(B*)sample.workers[0].lane.part[24].at;
    assert(!mw_stream_bind(&sample.io,c,&cfg,sample.workspace,sample.workspace_bytes));
    assert(sample.io.key_of[12287]==UINT16_MAX);
    /* All layers, actual matrix kernels, no weights or token selection. */
    t->read=zeros;
    const float *out;const uint32_t *route;
    assert(!__real_mw_text_step(t,248045,&out,&route));
    for(unsigned i=0;i<384;i++)assert(route[i]==i%8);
    for(unsigned i=0;i<VOCAB;i++)assert(out[i]==0);
    assert(!mw_text_clear(t));
    t->read=no_read;
}
