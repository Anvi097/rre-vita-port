#ifndef RRE_VITA_HOST_H
#define RRE_VITA_HOST_H

void rre_stop(int code);
void rre_gx_init(void);                                /* hle_gx.c */
void rre_gx_wait_ready(void); /* the renderer is up and remembered shaders are prepared (hle_gx.c) */
void rre_chip_wait_queue(void);                        /* chip_vita.c: GPU thread, after showing a picture */
void rre_chip_sample(void);                            /* chip_vita.c: profiler thread, every ms */
void rre_chip_status(double ms, unsigned pictures);    /* chip_vita.c: with each status */
void rre_vita_pin_main_thread(void);                   /* prof_vita.c: main thread -> core 0 */
int  rre_vita_core2(void);                             /* prof_vita.c: affinity mask of core 2 */
void rre_vita_profiler_start(void);                    /* prof_vita.c */
void rre_vita_gl_present(void);                       /* gl_vita.c */
void rre_vita_fatal(const char *msg) __attribute__((noreturn)); /* gl_vita.c: message box, then exit */
void rre_audio_vita_init(void);                        /* audio_vita.c */
extern volatile unsigned long long rre_audio_underruns, rre_audio_overflows, rre_audio_skips; /* audio_vita.c: output periods with no game audio */

#endif
