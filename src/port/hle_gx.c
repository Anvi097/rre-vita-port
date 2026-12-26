/*
 * GX hardware glue: the write-gather pipe at 0xCC008000.
 *
 * The CPU writes GPU commands to the pipe; hardware collects them into 32-byte
 * bursts and writes each burst to the CPU FIFO in main memory, at the processor
 * interface's write pointer (PI regs 0xCC00300C base, 0x10 end, 0x14 write
 * pointer). When that FIFO is linked to the GPU (CP control bit 4), the GPU
 * consumes it, so the bursts also go to the command decoder (gx/gx_fifo.c). When
 * it isn't (display list building), the data only lands in memory, which is what
 * GXEndDisplayList measures.
 *
 * Draw-done and draw-sync interrupts are raised by the decoder when it reaches
 * those commands (BP 0x45 / 0x48), as on hardware.
 *
 * The GPU side runs on its own host thread (as the real GPU runs alongside the
 * CPU, and because a GL context belongs to one thread): bursts are queued here
 * and decoded there. RRE_GX_SYNC=1 decodes inline on the guest thread instead.
 *
 * A race picture is about 15 KB of commands, written in 5,000 stores. Bursts are
 * gathered (out) and handed over a few KB at a time, or at the next event check:
 * a lock and a wake-up of the GPU thread for each 32 bytes cost the Vita's game
 * thread more than the commands themselves.
 */
#include <unistd.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>

#include "hle.h"
#include "gx/gx.h"

/* ---- GPU thread ---- */

static int gx_sync_mode;
static pthread_t gpu_thread;
static pthread_mutex_t q_mx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_data = PTHREAD_COND_INITIALIZER, q_space = PTHREAD_COND_INITIALIZER;
static uint8_t *q_buf;
static size_t q_len, q_cap;
#define Q_HIGH (8u << 20) /* producer waits when this much is queued */

/* Host hooks for the GPU thread (weak defaults: nothing to set up / poll). */
__attribute__((weak)) int rre_gpu_thread_init(void) { return 1; }
__attribute__((weak)) void rre_gpu_thread_idle(void) {}
__attribute__((weak)) void rre_host_thread_start(int role) { (void)role; }

volatile uint64_t rre_gpu_busy_ticks;
volatile int gx_stage;
volatile uint64_t gx_stage_since;

void gx_set_stage(int stage)
{
    gx_stage_since = ppc_timebase();
    gx_stage = stage;
}

size_t rre_gpu_queued(void) { return q_len; }

/* Set when the renderer is up, with any remembered shaders prepared. */
static int gpu_ready;

void rre_gx_wait_ready(void)
{
    while (!__atomic_load_n(&gpu_ready, __ATOMIC_ACQUIRE))
        usleep(5000);
}

static void *gpu_main(void *arg)
{
    (void)arg;
    rre_host_thread_start(RRE_THREAD_GPU);
    if (!rre_gpu_thread_init())
        gx_renderer = GX_RENDERER_SW;
    gx_init();
    __atomic_store_n(&gpu_ready, 1, __ATOMIC_RELEASE);
    uint8_t *work = NULL;
    size_t work_cap = 0;
    for (;;) {
        pthread_mutex_lock(&q_mx);
        while (!q_len) {
            struct timespec dl;
            clock_gettime(CLOCK_REALTIME, &dl);
            dl.tv_nsec += 10 * 1000000;
            dl.tv_sec += dl.tv_nsec / 1000000000;
            dl.tv_nsec %= 1000000000;
            if (pthread_cond_timedwait(&q_data, &q_mx, &dl) != 0 && !q_len) {
                pthread_mutex_unlock(&q_mx);
                rre_gpu_thread_idle(); /* e.g. window events */
                pthread_mutex_lock(&q_mx);
            }
        }
        /* take everything queued (swap buffers) */
        uint8_t *t = q_buf;
        size_t n = q_len, tc = q_cap;
        q_buf = work, q_cap = work_cap, q_len = 0;
        work = t, work_cap = tc;
        pthread_cond_broadcast(&q_space);
        pthread_mutex_unlock(&q_mx);
        uint64_t t0 = ppc_timebase();
        gx_set_stage(GX_STAGE_DECODE);
        gx_fifo_write_bytes(work, n);
        gx_process();
        if (gx_renderer == GX_RENDERER_GL && !__atomic_load_n(&q_len, __ATOMIC_RELAXED))
            gx_gl_present_flush(); /* nothing more queued: show the last picture now */
        gx_set_stage(GX_STAGE_WAIT);
        rre_gpu_busy_ticks += ppc_timebase() - t0;
        rre_gpu_thread_idle();
    }
    return NULL;
}

static void gpu_submit(const uint8_t *data, size_t n)
{
    if (gx_sync_mode) {
        for (size_t i = 0; i < n; i += 4)
            gx_fifo_write((uint32_t)data[i] << 24 | data[i + 1] << 16 | data[i + 2] << 8 | data[i + 3], 4);
        gx_process();
        if (gx_renderer == GX_RENDERER_GL)
            gx_gl_present_flush();
        return;
    }
    pthread_mutex_lock(&q_mx);
    rre_host_wait = "GPU queue space";
    while (q_len > Q_HIGH)
        pthread_cond_wait(&q_space, &q_mx);
    rre_host_wait = NULL;
    if (q_len + n > q_cap) {
        q_cap = q_cap ? q_cap * 2 : 1 << 20;
        q_buf = realloc(q_buf, q_cap);
    }
    memcpy(q_buf + q_len, data, n);
    q_len += n;
    pthread_cond_signal(&q_data);
    pthread_mutex_unlock(&q_mx);
}

/* ---- gather pipe ---- */

#define PI_FIFO_BASE 0xCC00300Cu
#define PI_FIFO_END  0xCC003010u
#define PI_FIFO_WPTR 0xCC003014u
#define CP_CTRL      0xCC000002u

static uint8_t  burst[32];
static unsigned burst_len;
static uint8_t  out[4096]; /* bursts not handed to the GPU thread yet */
unsigned rre_gx_out_len;

/* Hand over what is gathered. Called at every event check (ppc_poll), so before
 * the game can sleep waiting for the GPU. Guest thread. */
void rre_gx_submit(void)
{
    unsigned n = rre_gx_out_len;
    rre_gx_out_len = 0;
    if (n)
        gpu_submit(out, n);
}

#define mmio_store rre_mmio_store

/* a hardware register as last stored, without going through RD32's slow path */
static inline uint32_t reg32(uint32_t a)
{
    uint32_t v;
    memcpy(&v, ppc_mmio + (a & 0xFFFF), 4);
    return __builtin_bswap32(v);
}

static void flush_burst(void)
{
    uint32_t wp = reg32(PI_FIFO_WPTR), base = reg32(PI_FIFO_BASE) & 0x03FFFFE0u;
    uint32_t end = reg32(PI_FIFO_END) & 0x03FFFFE0u, addr = wp & 0x03FFFFE0u;
    if (addr && addr < 0x01800000u)
        memcpy(PPC_PTR(0x80000000u | addr), burst, 32);
    addr += 32;
    uint32_t wrap = wp & 0x04000000u;
    if (end && addr >= end)
        addr = base, wrap ^= 0x04000000u;
    uint32_t nwp = __builtin_bswap32(addr | wrap);
    memcpy(ppc_mmio + (PI_FIFO_WPTR & 0xFFFF), &nwp, 4);

    if ((ppc_mmio[(CP_CTRL & 0xFFFF) + 1] & 0x11) == 0x11) { /* GP read enabled and linked to the CPU FIFO */
        memcpy(out + rre_gx_out_len, burst, 32);
        rre_gx_out_len += 32;
        if (rre_gx_out_len == sizeof out || gx_sync_mode)
            rre_gx_submit();
    }
    burst_len = 0;
}

/* A store to the gather pipe (any address in 0xCC008xxx). */
void rre_gx_pipe_write(uint32_t v, int size)
{
    if (size == 4 && burst_len <= 28) {
        v = __builtin_bswap32(v);
        memcpy(burst + burst_len, &v, 4);
        if ((burst_len += 4) == 32)
            flush_burst();
        return;
    }
    for (int i = size - 1; i >= 0; i--) {
        burst[burst_len++] = (uint8_t)(v >> (8 * i));
        if (burst_len == 32)
            flush_burst();
    }
}

/* void GXCallDisplayList(void *list, u32 size), about 1,400 times in a race picture:
 * the command written straight into the pipe when the GX library has no state of
 * its own to send first (its data at r2-0x1C30: the dirty bits at 0x5AC, and at 0
 * whether the last primitive was flushed). */
HLE(GXCallDisplayList)
{
    uint32_t gxd = RD32(c->r[2] - 0x1C30u);
    if (RD32(gxd + 0x5AC) || !RD32(gxd)) {
        HLE_ORIG(GXCallDisplayList)(c);
        return;
    }
    rre_gx_pipe_write(0x40, 1);
    rre_gx_pipe_write(c->r[3], 4);
    rre_gx_pipe_write(c->r[4], 4);
}

/* Start the GPU side. The host sets gx_renderer first. */
void rre_gx_init(void)
{
    const char *e = getenv("RRE_GX_SYNC");
    gx_sync_mode = e && *e == '1';
    if (gx_sync_mode) {
        if (!rre_gpu_thread_init())
            gx_renderer = GX_RENDERER_SW;
        gx_init();
        gpu_ready = 1;
        return;
    }
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 1u << 20); /* the Vita's default thread stack is small */
    pthread_create(&gpu_thread, &attr, gpu_main, NULL);
    pthread_attr_destroy(&attr);
}
