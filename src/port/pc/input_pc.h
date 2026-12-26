#ifndef RRE_INPUT_PC_H
#define RRE_INPUT_PC_H

/* Add a scripted press, "BUTTON[|BUTTON...]@FRAME[+FRAMES]". Returns 0 if malformed. */
int rre_input_add_press(const char *spec);

/* Read key taps from the terminal (no-op if stdin isn't one). */
void rre_input_enable_keys(void);

/* Restore the terminal. */
void rre_input_shutdown(void);

/* pictures still to save one after another (the c key) */
extern int rre_shot_burst;

#endif
