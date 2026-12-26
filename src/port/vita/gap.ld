/*
 * vita-elf-create appends a few KB of SCE module data right after the code
 * segment, and fails ("segment 1 overlaps") if the data segment starts too soon
 * after it. Where the code ends depends on how big it compiles, so leave a fixed
 * 16 KB gap before the data segment instead of relying on page-alignment slack.
 */
SECTIONS
{
  . = . + 0x4000;
}
INSERT BEFORE .init_array;
