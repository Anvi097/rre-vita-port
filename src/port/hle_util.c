/* Helpers for HLE functions: strings and printf-style formatting from guest memory. */
#include <stdio.h>
#include <string.h>

#include "hle.h"

void hle_read_str(uint32_t addr, char *out, size_t n)
{
    size_t i = 0;
    if (!n)
        return;
    while (i + 1 < n) {
        char ch = (char)RD8(addr + (uint32_t)i);
        if (!ch)
            break;
        out[i++] = ch;
    }
    out[i] = 0;
}

void hle_format(Cpu *c, uint32_t fmt_addr, int first_gpr, char *out, size_t n)
{
    char fmt[1024];
    hle_read_str(fmt_addr, fmt, sizeof fmt);
    int gpr = first_gpr, fpr = 1, stack = 0;
    size_t o = 0;
    out[0] = 0;

#define NEXT_U32() (gpr <= 10 ? c->r[gpr++] : RD32(c->r[1] + 8 + 4 * (uint32_t)stack++))
    for (const char *p = fmt; *p && o + 1 < n;) {
        if (*p != '%') {
            out[o++] = *p++;
            continue;
        }
        /* collect one conversion spec: %[flags][width][.prec][len]conv */
        char spec[32];
        size_t s = 0;
        spec[s++] = *p++;
        while (*p && strchr("-+ #0123456789.", *p) && s < 20)
            spec[s++] = *p++;
        int longlong = 0;
        while (*p == 'h' || *p == 'l') {
            if (p[0] == 'l' && p[1] == 'l')
                longlong = 1, p++;
            p++;
        }
        char conv = *p ? *p++ : 0;
        char tmp[512];
        tmp[0] = 0;
        switch (conv) {
        case 'd': case 'i': case 'u': case 'x': case 'X': case 'o': case 'c': {
            unsigned long long v;
            if (longlong) {
                if (gpr <= 10 && !(gpr & 1)) /* 64-bit args start on an odd register */
                    gpr++;
                uint32_t hi = NEXT_U32(), lo = NEXT_U32();
                v = (unsigned long long)hi << 32 | lo;
            } else {
                v = NEXT_U32();
                if (conv == 'd' || conv == 'i')
                    v = (unsigned long long)(long long)(int32_t)v;
            }
            spec[s++] = 'l', spec[s++] = 'l', spec[s++] = conv, spec[s] = 0;
            if (conv == 'c')
                spec[s - 3] = 'c', spec[s - 2] = 0, snprintf(tmp, sizeof tmp, spec, (int)v);
            else
                snprintf(tmp, sizeof tmp, spec, v);
            break;
        }
        case 'p':
            snprintf(tmp, sizeof tmp, "0x%08X", NEXT_U32());
            break;
        case 's': {
            char str[256];
            uint32_t a = NEXT_U32();
            if (a)
                hle_read_str(a, str, sizeof str);
            else
                strcpy(str, "(null)");
            spec[s++] = 's', spec[s] = 0;
            snprintf(tmp, sizeof tmp, spec, str);
            break;
        }
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': {
            double d = fpr <= 8 ? c->f[fpr++].d : 0.0;
            spec[s++] = conv, spec[s] = 0;
            snprintf(tmp, sizeof tmp, spec, d);
            break;
        }
        case '%':
            strcpy(tmp, "%");
            break;
        default:
            snprintf(tmp, sizeof tmp, "%%%c", conv);
            break;
        }
        for (const char *t = tmp; *t && o + 1 < n;)
            out[o++] = *t++;
    }
#undef NEXT_U32
    out[o] = 0;
}

/*
 * fn_802912C4(array, constructor, destructor, size, count): the compiler's array
 * constructor (__construct_array). Many of the game's constructors are a single
 * blr (vectors and matrices left as they are), called once per element; those
 * arrays need nothing done.
 */
void o_802912C4(Cpu *c);
void f_802912C4(Cpu *c)
{
    if (RD32(c->r[4]) != 0x4E800020u)
        o_802912C4(c);
}
